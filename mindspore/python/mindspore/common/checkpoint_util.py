# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Checkpoint related classes and functions."""
from __future__ import absolute_import

import json
import os
import time
import sys
import multiprocessing
from multiprocessing import shared_memory, resource_tracker
from mindspore import log as logger
from mindspore.communication.management import get_rank
from mindspore.common.memory_snapshot import create_server, get_current_tcp_server, \
    get_backup_tcp_server, create_tcp_server, create_tcp_client, check_memory_port, check_tcp_port, \
    connect_socket_server, PerceptionManager, connect_tcp_server


def _create_memory_snapshot_server(memory_snapshot, perception_dict, remove_redundancy):
    """Create memory snapshot server"""
    socket_address = ""
    if memory_snapshot:
        perception = PerceptionManager()
        perception.from_dict(perception_dict)
        directory = os.path.join(os.getcwd(), "save_server")
        if not os.path.exists(directory):
            os.mkdir(directory)
        try:
            rank_id = get_rank()
        except RuntimeError:
            rank_id = 0
            logger.info("For, 'ModelCheckpoint', get rank failed, maybe training on single device")
        socket_name = "save_server_socket_" + str(rank_id)
        socket_address = os.path.join(directory, socket_name)
        if not os.path.exists(socket_address):
            logger.warning(f"The memory snapshot server was successfully created {socket_address}.")
            create_server(rank_id, socket_address, remove_redundancy)
        else:
            logger.warning(f"The memory snapshot server already exists {socket_address}.")


def _create_node_ckpt_store_server(memory_snapshot, moe_stride, perception_dict):
    """Create node ckpt store server""" 
    if memory_snapshot:
        perception = PerceptionManager()
        perception.from_dict(perception_dict)
        rank_id = int(get_rank())
        directory = os.path.join(os.getcwd(), "save_server")
        socket_name = "save_server_socket_" + str(rank_id)
        socket_address = os.path.join(directory, socket_name)
        host, port = None, None
        host, port = get_current_tcp_server(int(get_rank()), moe_stride)
        if not os.path.exists(socket_address):
            logger.warning(f"The tcp server was successfully created {host} {port}.")
            create_tcp_server(host, port)
        else:
            logger.warning(f"The tcp server already exists {host} {port}.")


def prefetch_ckpt(memory_snapshot, moe_stride, perception_dict):
    """
    Prefetch checkpoint data from local or backup nodes into shared memory.

    It is used during checkpoint loading when memory snapshot mode is enabled. It first 
    checks whether a local memory snapshot already exists. If not, it attempts to fetch 
    checkpoint data from a backup node via TCP communication and writes the received data 
    into shared memory for fast recovery.

    Args:
        memory_snapshot (bool): Whether memory snapshot mode is enabled.
        moe_stride (int): MoE stride used to locate the correct TCP server.
    """
    s = time.time()
    if memory_snapshot:
        perception = PerceptionManager()
        perception.from_dict(perception_dict)
        rank_id = int(get_rank())
        current_host, current_port = get_current_tcp_server(rank_id, moe_stride)
        backup_host, backup_port = get_backup_tcp_server(rank_id, moe_stride)
        while True:
            if check_memory_port():
                break
        while True:
            if check_tcp_port(current_host, current_port):
                break
        recv = connect_tcp_server("get_length")
        shm_size, ckpt_size = map(int, recv.split(","))
        if shm_size != 0:
            logger.warning("The memory snapshot exists ckpt.")
        else:
            while True:
                if check_tcp_port(backup_host, backup_port):
                    break
            recv = connect_tcp_server("get_length", True)
            shm_size, ckpt_size = map(int, recv.split(','))
            if ckpt_size == 0:
                logger.warning("All nodes are new.")
            else:
                sock = create_tcp_client(backup_host, backup_port)
                conn = sock.connect_to_server()
                sock.send_data(conn, "load_copy_ckpt".encode())
                data = sock.recv_data(conn)
                total_data = bytearray()
                bytes_received = len(data)
                total_data.extend(data)
                while bytes_received < ckpt_size:
                    chunk = sock.recv_data(conn)
                    total_data.extend(chunk)
                    bytes_received += len(chunk)
                sock.close(conn)
                recv = connect_socket_server(f"ckpt_size{shm_size},{ckpt_size}")
                logger.warning(recv)
                share_memory_name = "memory_cache_" + str(rank_id)
                share_mem = shared_memory.SharedMemory(name=share_memory_name,create=False)
                resource_tracker.unregister("/" + share_memory_name, "shared_memory")
                buff = share_mem.buf
                buff[:ckpt_size] = total_data
                share_mem.close()
    logger.warning(f"Prefetch_ckpt time: {time.time() - s}")


MEMORY_SNAPSHOT = bool(int(sys.argv[1]))
MOE_STRIDE = int(sys.argv[2])
PERCEPTION_DICT = json.loads(sys.argv[3])
REMOVE_REDUNDANCY = bool(int(sys.argv[4]))
p = multiprocessing.Process(target=_create_node_ckpt_store_server,
                            args=(MEMORY_SNAPSHOT, MOE_STRIDE, PERCEPTION_DICT,))
p.start()
p = multiprocessing.Process(target=_create_memory_snapshot_server, args=(MEMORY_SNAPSHOT, PERCEPTION_DICT,
                                                                         REMOVE_REDUNDANCY))
p.start()
p = multiprocessing.Process(target=prefetch_ckpt,args=(MEMORY_SNAPSHOT, MOE_STRIDE, PERCEPTION_DICT,))
p.start()
