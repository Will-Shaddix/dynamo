// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! POSIX I/O executor for disk transfers without GDS.
//!
//! This module provides a fallback for disk transfers using standard POSIX
//! `pread` and `pwrite` operations. It uses a thread pool (via `tokio::task::spawn_blocking`)
//! to avoid blocking the async executor.

use crate::{
    BlockId,
    transfer::{
        PhysicalLayout, TransferContext, strategy::TransferStrategy,
        context::TransferCompleteNotification,
    },
};
use anyhow::{anyhow, Result};
use std::ops::Range;
use std::os::fd::BorrowedFd;
use tokio::task::spawn_blocking;

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_posix_transfer(
    src: &PhysicalLayout,
    dst: &PhysicalLayout,
    src_block_ids: &[BlockId],
    dst_block_ids: &[BlockId],
    layer_range: Option<Range<usize>>,
    strategy: TransferStrategy,
    ctx: &TransferContext,
) -> Result<TransferCompleteNotification> {
    // Determine the type of transfer
    let is_read = match strategy {
        TransferStrategy::PosixRead => true, // Disk to Host
        TransferStrategy::PosixWrite => false, // Host to Disk
        _ => return Err(anyhow!("Invalid strategy for POSIX executor: {:?}", strategy)),
    };

    // Extract file descriptor and memory layout
    let (disk_layout, mem_layout, disk_blocks, mem_blocks) = if is_read {
        (src, dst, src_block_ids, dst_block_ids)
    } else {
        (dst, src, dst_block_ids, src_block_ids)
    };

    let fd = match disk_layout.location() {
        crate::transfer::StorageKind::Disk(fd) => fd as std::os::fd::RawFd,
        _ => return Err(anyhow!("POSIX transfer disk layout is not on Disk")),
    };

    // Validate we're transferring to/from accessible memory
    match mem_layout.location() {
        crate::transfer::StorageKind::System | crate::transfer::StorageKind::Pinned => {}
        _ => return Err(anyhow!("POSIX transfer memory layout must be System or Pinned")),
    }

    let disk_blocks = disk_blocks.to_vec();
    let mem_blocks = mem_blocks.to_vec();
    let src_layout = src.layout().clone();
    let _dst_layout = dst.layout().clone();
    
    // Check compatibility before we spawn the task
    crate::transfer::validate_layout_compatibility(src, dst)?;

    let layers = layer_range.unwrap_or(0..src_layout.num_layers());

    let mem_layout = mem_layout.clone();
    let disk_layout = disk_layout.clone();

    let event = ctx.event_system().new_event()?;
    let handle = event.into_handle();
    let awaiter = ctx.event_system().awaiter(handle)?;
    let system = ctx.event_system().clone();

    // Spawn blocking task
    spawn_blocking(move || {
        let result = (|| -> Result<()> {
            // Whole block optimization check
            let mem_fc = mem_layout.layout().is_fully_contiguous();
            let disk_fc = disk_layout.layout().is_fully_contiguous();
            
            // if layer_range is None or full-sized layer_range
            let is_full_block = layers.start == 0 && layers.end == src_layout.num_layers();
            let use_whole_block = mem_fc && disk_fc && is_full_block;

            if use_whole_block {
                let bytes_per_block = src_layout.config().bytes_per_block();
                
                for (&disk_id, &mem_id) in disk_blocks.iter().zip(mem_blocks.iter()) {
                    let mem_region = mem_layout.memory_region(mem_id, 0, 0)?;
                    let disk_region = disk_layout.memory_region(disk_id, 0, 0)?;
                    
                    let mem_ptr = mem_region.addr() as *mut u8;
                    let mem_slice = unsafe { std::slice::from_raw_parts_mut(mem_ptr, bytes_per_block) };
                    let disk_offset = disk_region.addr() as libc::off_t;
                    let borrowed_fd = unsafe { BorrowedFd::borrow_raw(fd) };

                    if is_read {
                        nix::sys::uio::pread(borrowed_fd, mem_slice, disk_offset)?;
                    } else {
                        nix::sys::uio::pwrite(borrowed_fd, mem_slice, disk_offset)?;
                    }
                }
            } else {
                for (&disk_id, &mem_id) in disk_blocks.iter().zip(mem_blocks.iter()) {
                    for layer in layers.clone() {
                        for outer in 0..src_layout.outer_dim() {
                            let mem_region = mem_layout.memory_region(mem_id, layer, outer)?;
                            let disk_region = disk_layout.memory_region(disk_id, layer, outer)?;

                            let chunk_size = mem_region.size();
                            if chunk_size != disk_region.size() {
                                return Err(anyhow!("Chunk size mismatch"));
                            }

                            let mem_ptr = mem_region.addr() as *mut u8;
                            let mem_slice = unsafe { std::slice::from_raw_parts_mut(mem_ptr, chunk_size) };
                            let disk_offset = disk_region.addr() as libc::off_t;
                            let borrowed_fd = unsafe { BorrowedFd::borrow_raw(fd) };

                            if is_read {
                                nix::sys::uio::pread(borrowed_fd, mem_slice, disk_offset)?;
                            } else {
                                nix::sys::uio::pwrite(borrowed_fd, mem_slice, disk_offset)?;
                            }
                        }
                    }
                }
            }
            Ok(())
        })();

        match result {
            Ok(_) => {
                let _ = system.trigger(handle);
            }
            Err(e) => {
                let _ = system.poison(handle, e.to_string());
            }
        }
    });

    Ok(TransferCompleteNotification::from_awaiter(awaiter))
}
