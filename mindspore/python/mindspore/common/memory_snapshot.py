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
# pylint:disable=redefined-builtin
"""memory snapshot."""
import threading
import socket
import os
import binascii
import gc
import stat
import time
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory, resource_tracker, Event, Process
import numpy as np
import mindspore.communication as comm
from mindspore.common.tensor import Tensor
from mindspore.communication.management import get_rank, get_group_size
from mindspore.common.file_system import FileSystem
from mindspore import log as logger
from mindspore.parallel._auto_parallel_context import _get_auto_parallel_context

LOCAL_WORKER = 8
TIMEOUT = None
TCP_BUFFER_SIZE = 65536
SLICE_SIZE = 512 * 1024
BACKUP_POLICY = "pair"

_ckpt_fs = FileSystem()
_is_shm_size_sent = False
server={}
backup_server={}

_directory = os.path.join(os.getcwd(), "save_server")
_socket_name = "save_server_socket_" + str(get_rank())
_socket_address = os.path.join(_directory, _socket_name)


def connect_socket_server(data, specified_rank_id=None):
    """
    Send data to socket server and receive response.

    Args:
        data (str): Data to be sent.
        specified_rank_id (int, optional): Target rank ID.

    Returns:
        str: Response received from the socket server.
    """
    addr = _socket_address if specified_rank_id is None else _replace_socket_address(specified_rank_id)
    client = create_client(addr)
    connect = client.connect_to_server()
    client.send_data(connect, data.encode())
    recv = client.recv_data(connect).decode()
    client.close(connect)
    return recv


def connect_socket_server_without_recv(data, specified_rank_id=None):
    """
    Send data to the socket server without waiting for a response.

    Args:
        data (str): Data to be sent.
        specified_rank_id (int, optional): Target rank ID.
    """
    addr = _socket_address if specified_rank_id is None else _replace_socket_address(specified_rank_id)
    client = create_client(addr)
    connect = client.connect_to_server()
    client.send_data(connect, data.encode())
    client.close(connect)


def _replace_socket_address(specified_rank_id):
    """Return the socket address corresponding to the specified rank ID."""
    if specified_rank_id is None:
        specified_socket_name = _socket_name
    else:
        specified_socket_name = "save_server_socket_" + str(specified_rank_id)
    return os.path.join(_directory, specified_socket_name)


def connect_tcp_server(data, use_backup=False, moe_stride=0, specified_rank_id=None):
    """
    Send data to the TCP server and receive a response.

    Args:
        data (str): Data to be sent.
        use_backup (bool, optional): Whether to connect to the backup TCP server. Defaults to False.
        moe_stride (int, optional): MoE stride for selecting the TCP server.
        specified_rank_id (int, optional): Target rank ID.

    Returns:
        str: Response received from the TCP server.
    """
    rank_id = get_rank() if specified_rank_id is None else specified_rank_id
    if use_backup:
        host, port = get_backup_tcp_server(rank_id, moe_stride)
    else:
        host, port = get_current_tcp_server(rank_id, moe_stride)
    client = create_tcp_client(host, port)
    connect = client.connect_to_server()
    client.send_data(connect, data.encode())
    recv = client.recv_data(connect).decode("utf-8", "ignore")
    client.close(connect)
    return recv


def connect_tcp_server_without_recv(data, use_backup=False, moe_stride=0, specified_rank_id=None):
    """
    Send data to the TCP server without waiting for a response.

    Args:
        data (str): Data to be sent.
        use_backup (bool, optional): Whether to connect to the backup TCP server. Defaults to False.
        moe_stride (int, optional): MoE stride for selecting the TCP server.
        specified_rank_id (int, optional): Target rank ID.
    """
    rank_id = get_rank() if specified_rank_id is None else specified_rank_id
    if use_backup:
        host, port = get_backup_tcp_server(rank_id, moe_stride)
    else:
        host, port = get_current_tcp_server(rank_id)
    client = create_tcp_client(host, port)
    connect = client.connect_to_server()
    client.send_data(connect, data.encode())
    client.close(connect)


def connect_tcp_server_and_get_data(data, specified_rank_id, transmission_size):
    """
    Send data to the TCP server and receive a fixed-size binary payload.

    Args:
        data (str): Data to be sent.
        specified_rank_id (int): Target rank ID.
        transmission_size (int): Expected size of the received data in bytes.

    Returns:
        bytearray: Binary data received from the TCP server.
    """
    host, port = get_current_tcp_server(specified_rank_id)
    client = create_tcp_client(host, port)
    connect = client.connect_to_server()
    client.send_data(connect, data.encode())
    data = client.recv_data(connect)
    total_data = bytearray()
    bytes_received = len(data)
    total_data.extend(data)
    while bytes_received < transmission_size:
        chunk = client.recv_data(connect)
        total_data.extend(chunk)
        bytes_received += len(chunk)
    client.close(connect)
    return total_data


def check_memory_port():
    """Check whether the UNIX socket server is reachable."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    result = sock.connect_ex((_socket_address))
    sock.close()
    return result == 0


def check_tcp_port(ip, port):
    """Check whether a TCP port is reachable on the given IP address."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex((ip, port))
    sock.close()
    return result == 0


def _save_into_disk_with_safetensors(data, tmp_name, ckpt_file_name):
    """Write CKPT bytes data into protobuf file with safetensors format."""
    s = time.time()
    try:
        with open(tmp_name, "wb") as f:
            f.write(data)
        if not os.path.exists(tmp_name):
            logger.warning(f"Rename failed, can't find {tmp_name}, it is possible that multiple processes have "
                           f"simultaneously modified a file.")
        else:
            os.rename(tmp_name, ckpt_file_name)
            os.chmod(ckpt_file_name, stat.S_IRUSR)
    except BaseException as e:
        logger.critical("Failed to save the checkpoint file %s. Maybe don't have the permission to write files, "
                        "or the disk space is insufficient and so on.", ckpt_file_name)
        raise e
    logger.warning(f"Save_into_disk_with_safetensors time: {time.time() - s}")


def _save_into_disk_with_ckpt(data, crc_info, tmp_name, ckpt_file_name):
    """Write CKPT bytes data into protobuf file with ckpt format."""
    s = time.time()
    try:
        with _ckpt_fs.create(tmp_name, *_ckpt_fs.create_args) as f:
            f.write(data)
            if crc_info:
                f.write(crc_info)
        if not os.path.exists(tmp_name):
            logger.warning(f"Rename failed, can't find {tmp_name}, it is possible that multiple processes have "
                           f"simultaneously modified a file.")
        else:
            os.rename(tmp_name, ckpt_file_name)
            os.chmod(ckpt_file_name, stat.S_IRUSR)
    except BaseException as e:
        logger.critical("Failed to save the checkpoint file %s. Maybe don't have the permission to write files, "
                        "or the disk space is insufficient and so on.", ckpt_file_name)
        raise e
    logger.warning(f"Save_into_disk_with_ckpt time: {time.time() - s}")


class SocketServer:
    """
    A UNIX domain socket server for local checkpoint management.

    It coordinates checkpoint metadata, shared memory usage,and asynchronous persistence. 
    It also triggers inter-node checkpoint transfer when required.
    """
    def __init__(self, rank, server_address, remove_redundancy):
        """Initialize the socket server with rank and server address."""
        self.rank = rank
        self.crc_check = False
        self.shm = None
        self.backup = None
        self.ckpt_file_name = None
        self.ckpt_size = 0
        self.shm_size = 0
        self.moe_stride = 0
        self.skipped_expert_flag = False
        self.remove_redundancy = remove_redundancy

        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server_address = server_address
        self.sock.bind(self.server_address)
        self.sock.listen(10)

    def create_share_memory(self, ckpt_size):
        """Create shared memory."""
        shared_memory_name = "memory_cache_" + str(self.rank)
        self.shm = shared_memory.SharedMemory(create=True, size=ckpt_size, name=shared_memory_name)

    def _wait_save_thread_end(self):
        """Wait for all save and transfer threads to finish."""
        thread_list = threading.enumerate()
        for thread in thread_list:
            if thread.name in ("_save_into_disk_with_ckpt",
                                "_save_into_disk_with_safetensors",
                                "transfer_checkpoints_between_nodes"):
                thread.join()

    def _handle_ckpt_backup_and_persist(self, raw_data):
        """
        Handle checkpoint backup to memory and disk, and transfer to other nodes.

        Args:
            raw_data (str): Raw command string from the client containing checkpoint metadata.
        """
        words = raw_data.split(",")
        tmp_name = words[1]
        self.ckpt_file_name = words[2]
        format = words[3]
        if self.skipped_expert_flag:
            self.ckpt_size = int(words[4])
        if format == "ckpt":
            if self.crc_check:
                self.backup = bytes(self.shm.buf[:(self.ckpt_size - 17)])
                crc_num = binascii.crc32(self.backup, 0)
                crc_info = "crc_num".encode() + crc_num.to_bytes(10, byteorder="big")
                self.shm.buf[(self.ckpt_size - 17):self.ckpt_size] = crc_info
            else:
                self.backup = bytes(self.shm.buf[:self.ckpt_size])
                crc_info = b""
            thread_1 = threading.Thread(target=_save_into_disk_with_ckpt,
                                        args=(self.backup, crc_info, tmp_name, self.ckpt_file_name,),
                                        name="_save_into_disk_with_ckpt")
            thread_1.start()
        else:
            self.backup = bytes(self.shm.buf[:self.ckpt_size])
            thread_1 = threading.Thread(target=_save_into_disk_with_safetensors,
                                        args=(self.backup, tmp_name, self.ckpt_file_name,),
                                        name="_save_into_disk_with_safetensors")
            thread_1.start()
        thread_2 = threading.Thread(target=_transfer_checkpoints_between_nodes,
                                    args=(self.shm, self.shm_size, self.ckpt_size,self.moe_stride,
                                          self.remove_redundancy, self.skipped_expert_flag,),
                                    name="transfer_checkpoints_between_nodes")
        thread_2.start()
        cleanup_thread = threading.Thread(target=self._cleanup_after_save,
                                          args=(thread_1, thread_2), daemon=True)
        cleanup_thread.start()

    def _handle_prepare_ckpt_storage(self, raw_data):
        """
        Prepare shared memory for checkpoint storage.

        Args:
            raw_data (str): Raw command string containing checkpoint size information.

        Returns:
            bool: True if shared memory was created, False if it already existed.
        """
        if raw_data[:9] == "ckpt_size":
            ckpt_length = raw_data[9:]
            shm_size, ckpt_size = ckpt_length.split(",")
            self.shm_size = int(shm_size)
            self.ckpt_size = int(ckpt_size)
        elif raw_data[:11] == "ckpt_length":
            ckpt_length = raw_data[11:-1]
            self.ckpt_size = int(ckpt_length)
            self.shm_size = self.ckpt_size
            self.crc_check = bool(int(raw_data[-1]))
        elif raw_data[:18] == "safetensors_length":
            ckpt_length = raw_data[18:]
            self.ckpt_size = int(ckpt_length)
            self.shm_size = self.ckpt_size
        if self.shm is None:
            self.create_share_memory(self.shm_size)
            return True
        return False

    def _cleanup_after_save(self, thread1, thread2):
        """Wait for save and transfer threads to finish and cleanup memory."""
        thread1.join()
        if thread2 is not None:
            thread2.join()
        self.backup = None
        gc.collect()

    def _unlink_share_memory(self):
        """Unlink the shared memory to free resources."""
        self.shm_size = 0
        self.ckpt_size = 0
        self.shm.close()
        self.shm.unlink()
        self.shm = None

    def wait_and_deal_client_connect(self):
        """
        Wait for client connections and handle checkpoint commands.

        This function listens on the socket and handles commands such as loading
        checkpoints, saving checkpoints, transferring data, and unlinking shared memory.
        """
        while True:
            connection = self.sock.accept()[0]
            data = connection.recv(1024 * SLICE_SIZE)
            raw_data = data.decode("utf-8", "ignore")
            if raw_data == "load_ckpt":
                connection.sendall(str(self.ckpt_size).encode())
            elif raw_data == "wait_save":
                self._wait_save_thread_end()
                connection.sendall(b"")
            elif raw_data == "get_length":
                connection.sendall(str(self.shm_size).encode())
            elif raw_data[:8] == "save_end":
                self._handle_ckpt_backup_and_persist(raw_data)
            elif raw_data[:9] == "ckpt_size" or raw_data[:11] == "ckpt_length" or raw_data[:18] == "safetensors_length":
                shm_flag = self._handle_prepare_ckpt_storage(raw_data)
                if shm_flag:
                    connection.sendall(b"Create share_memory successful.")
                else:
                    connection.sendall(b"Shared memory already exists.")
            elif raw_data[:10] == "moe_stride":
                moe_stride = raw_data[10:-1]
                self.moe_stride = int(moe_stride)
                skipped_expert_flag = raw_data[-1]
                self.skipped_expert_flag = bool(int(skipped_expert_flag))
            elif raw_data[:5] == "trans":
                perception_str = raw_data[5:]
                perception_dict = json.loads(perception_str)
                perception = PerceptionManager()
                perception.from_dict(perception_dict)
                get_backup_rank(0)
            elif raw_data == "train_end":
                connection.close()
                return
            elif raw_data == "":
                logger.warning("Test memory connect!")
            elif raw_data == "unlink_shm":
                self._unlink_share_memory()
            connection.close()


class SocketClient:
    """
    A UNIX domain socket client for local checkpoint coordination.

    It communicates with the local SocketServer to send control commands and checkpoint 
    metadata, and to receive status information during checkpoint save and load workflows.
    """
    def __init__(self, server_address):
        self.server_address = server_address

    def connect_to_server(self):
        """Establish a connection to the server."""
        socket.setdefaulttimeout(TIMEOUT)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.server_address)
        return sock

    def close(self, sock):
        """Close the socket connection."""
        sock.close()

    def send_data(self, sock, data):
        """Send info by socket."""
        sock.sendall(data)

    def recv_data(self, sock):
        """Receive the socket info."""
        sock.settimeout(TIMEOUT)
        recv_data = sock.recv(1024*SLICE_SIZE)
        return recv_data


def create_server(rank, socket_file, remove_redundancy):
    """Create a memory snapshot server."""
    socket_server_obj = SocketServer(rank, socket_file, remove_redundancy)
    socket_server_obj.wait_and_deal_client_connect()
    if socket_server_obj.shm:
        try:
            share_mem_name = "memory_cache_" + str(socket_server_obj.rank)
            resource_tracker.register("/" + share_mem_name, 'shared_memory')
            socket_server_obj.shm.close()
            socket_server_obj.shm.unlink()
            logger.warning(f"Rank {socket_server_obj.rank} unlink shm.")
        except RuntimeError:
            logger.warning(f"Rank {socket_server_obj.rank} unlink shm failed, maybe removed.")
        socket_server_obj.shm = None
    cur_path = os.getcwd()
    socket_path = os.path.join(cur_path, "save_server")
    try:
        if os.path.exists(socket_file):
            os.remove(socket_file)
            os.rmdir(socket_path)
    except OSError:
        logger.warning(f"Can not delete {socket_path}.")


def create_client(socket_file):
    """Create a memory snapshot client."""
    socket_client_obj = SocketClient(socket_file)
    return socket_client_obj


def _transfer_checkpoints_between_nodes(shm, shm_size, ckpt_size, moe_stride=0, remove_redundancy=False,
                                        skipped_expert_flag=False):
    """
    Transfer checkpoint data between nodes using shared memory and TCP sockets.

    It coordinates checkpoint transfer in both standard and MoE(Mixture of Experts) 
    scenarios. It optionally sends shared memory metadata only once per process and transfers 
    checkpoint content to a backup node via TCP.

    Args:
        shm_size (int): Size of the shared memory region used for checkpoints.
        ckpt_size (int): Size of the checkpoint data to be transferred.
        moe_stride (int, optional): MoE stride indicating expert sharding.
            If non-zero, MoE-specific transfer logic is enabled. Defaults to 0.
        skipped_expert_flag (bool, optional): Whether the current expert should
            skip checkpoint transfer in MoE mode. Defaults to False.
    """
    rank_id = get_rank()
    global _is_shm_size_sent
    if moe_stride != 0:
        if not _is_shm_size_sent:
            connect_tcp_server_without_recv(f"shm_size{shm_size}", True, moe_stride=moe_stride)
            _is_shm_size_sent = True
        if not skipped_expert_flag and not remove_redundancy:
            connect_tcp_server_without_recv(f"self_shm{ckpt_size}")
            logger.warning("Transfer ckpt by rank self.")
            return

    pb_content = bytes(shm.buf[:ckpt_size])
    connect_tcp_server_without_recv(f"{ckpt_size}", True)
    logger.warning(f"Sending checkpoint of size: {ckpt_size} bytes")

    host, port = get_backup_tcp_server(int(rank_id))
    client = create_tcp_client(host, port)
    connect = client.connect_to_server()
    client.send_data(connect, pb_content)
    client.close(connect)


def generate_server_hostip():
    """
    Generate TCP server host and port mappings for each rank.

    It reads node information from the JSON file `all_node_info.json` under the directory 
    specified by the `NODE_BACKUP_PATH` environment variable. It then assigns a TCP port to each 
    rank based on the local worker index and populates the global server mapping.

    The resulting mapping format is:
        server[rank] = [host_ip, port]

    Environment Variables:
        NODE_BACKUP_PATH (str): Base path containing node metadata.
    """
    backup_path = os.getenv("NODE_BACKUP_PATH")
    if backup_path:
        json_file_path = os.path.join(backup_path, "all_node_info.json")
        try:
            with open(json_file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
                data = dict(sorted(data.items()))
            for rank_id, host_ip in data.items():
                rank = int(rank_id.split(":")[1].strip())
                port = 8080 + rank % LOCAL_WORKER
                server[rank] = [host_ip.split(":")[1].strip(), port]
        except FileNotFoundError:
            logger.warning(f"File not found: {json_file_path}")
    else:
        logger.warning("NODE_BACKUP_PATH environment variable is not set.")


def get_backup_rank(moe_stride):
    """
    Generate backup rank mappings.

    Args:
        moe_stride (int): MoE stride used to determine rank pairing.
            If non-zero, it is used as the stride. Otherwise, a default local worker is used.
    """
    rank_num = get_group_size()
    node_num = rank_num // LOCAL_WORKER
    if moe_stride != 0:
        stride = moe_stride
    else:
        perception = PerceptionManager()
        if 1 < perception.pipeline_stage <= node_num:
            stride = perception.size_per_pipeline_stage
        else:
            stride = LOCAL_WORKER
    if BACKUP_POLICY == "pair":
        for i in server:
            if i // stride % 2 == 0:
                backup_server[i] = server[i + stride]
            else:
                backup_server[i] = server[i - stride]
    elif BACKUP_POLICY == "ring":
        for i in server:
            if i < rank_num - LOCAL_WORKER:
                backup_server[i] = server[i + LOCAL_WORKER]
            else:
                backup_server[i] = server[i % LOCAL_WORKER]
    else:
        raise ValueError(f"Unknown BACKUP_POLICY type: {BACKUP_POLICY}")


class TcpServer:
    """
    A TCP-based server for inter-node checkpoint backup communication.

    It handles checkpoint metadata exchange and checkpoint data transfer between nodes,
    enabling redundancy and recovery in distributed training environments.
    """
    def __init__(self, host, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(((host, port)))
        self.sock.listen(10)
        self.rank_id = get_rank()
        self.copy_ckpt = bytearray()
        self.ckpt_size = 0
        self.shm_size = 0
        self.shm_backup = None
        self.shm_state = False
        self.need_shm_connection = None

    def wait_and_deal_client_connect(self):
        """Wait for client connections and process incoming requests."""
        while True:
            connection, _ = self.sock.accept()
            while True:
                data = connection.recv(TCP_BUFFER_SIZE)
                if data == b"" :
                    logger.warning("Test tcp connect!")
                    break
                if len(data) < 400:
                    if data.decode("utf-8", "ignore").startswith("load_copy_ckpt"):
                        connection.sendall(self.copy_ckpt)
                    elif data.decode("utf-8", "ignore").startswith("get_length"):
                        send_str = f"{self.shm_size},{self.ckpt_size}"
                        connection.sendall(send_str.encode())
                    elif data.decode("utf-8", "ignore").startswith("train_end"):
                        connection.close()
                        logger.warning("TCP server has closed successfully.")
                        return
                    elif data.decode("utf-8", "ignore").startswith("get_need_shm_len"):
                        raw_data = data.decode("utf-8", "ignore")
                        need_rank = raw_data[17:]
                        need_shared_memory_name = "memory_cache_" + str(need_rank)
                        shm_connect = shared_memory.SharedMemory(create=False, name=need_shared_memory_name)
                        resource_tracker.unregister("/" + need_shared_memory_name, "shared_memory")
                        pb_length = shm_connect.size
                        connection.sendall(str(pb_length).encode())
                        self.need_shm_connection = shm_connect
                    elif data.decode("utf-8", "ignore").startswith("load_need_shm_ckpt"):
                        chunk_size = 16 * SLICE_SIZE
                        total = len(self.need_shm_connection.size)
                        sent = 0
                        while sent < total:
                            end = min(sent + chunk_size, total)
                            connection.sendall(self.need_shm_connection.buf[sent:end])
                            sent = end
                        self.need_shm_connection.close()
                        self.need_shm_connection = None
                    elif data.decode("utf-8", "ignore").startswith("pre_shm"):
                        if not self.shm_state:
                            backup_shared_memory_name = "backup_memory_cache_" + str(self.rank_id)
                            backup_size = len(self.copy_ckpt)
                            self.shm_backup = shared_memory.SharedMemory(create=True, size=backup_size,
                                                                         name=backup_shared_memory_name)
                            self.shm_backup.buf[:] = self.copy_ckpt
                            self.shm_state = True
                            self.copy_ckpt = None
                            connection.sendall(b"Early deposit successfully!")
                        else:
                            connection.sendall(b"Backup Shared memory already exists!")
                    elif data.decode("utf-8", "ignore").startswith("unlink_shm"):
                        self._unlink_share_memory()
                        connection.sendall(b"unlink backup shared memory successfully!")
                    elif data.decode("utf-8", "ignore").startswith("shm_size"):
                        self.shm_size = int(data.decode("utf-8", "ignore")[8:])
                    elif data.decode("utf-8", "ignore").startswith("self_shm"):
                        self.ckpt_size = int(data.decode("utf-8", "ignore")[8:])
                        share_memory_name = "memory_cache_" + str(self.rank_id)
                        shm = shared_memory.SharedMemory(name=share_memory_name, create=False)
                        resource_tracker.unregister("/" + share_memory_name, "shared_memory")
                        self.copy_ckpt = bytes(shm.buf[:self.ckpt_size])
                        shm.close()
                    else:
                        self.ckpt_size = int(data.decode("utf-8", "ignore"))
                        if self.shm_size == 0:
                            self.shm_size = self.ckpt_size
                        logger.warning(f"Received checkpoint of size: {self.ckpt_size} bytes")
                    break

                total_data = bytearray()
                bytes_received = len(data)
                total_data.extend(data)
                while bytes_received < self.ckpt_size:
                    chunk = connection.recv(TCP_BUFFER_SIZE)
                    total_data.extend(chunk)
                    bytes_received += len(chunk)
                self.copy_ckpt = total_data
                break
            connection.close()

    def _unlink_share_memory(self):
        """Unlink the backup shared memory and free resources."""
        self.shm_backup.close()
        self.shm_backup.unlink()
        self.shm_backup = None
        self.shm_state = False


def create_tcp_server(host, port):
    """
    Create a TCP server and wait for client connections.

    Args:
        host (str): The host address for the TCP server.
        port (int): The port number for the TCP server.
    """
    socket_server_obj = TcpServer(host, port)
    socket_server_obj.wait_and_deal_client_connect()


class TCPClient:
    """
    A TCP client for inter-node checkpoint communication.

    It connects to a remote TCP server to send and receive checkpoint-related metadata or 
    data during inter-node backup and synchronization workflows.
    """
    def __init__(self, host, port):
        self.host = host
        self.port = port

    def connect_to_server(self):
        """Establish a TCP connection to the server."""
        socket.setdefaulttimeout(TIMEOUT)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((self.host, self.port))
        return sock

    def close(self, sock):
        """Close the TCP connection."""
        sock.close()

    def send_data(self, sock, data):
        """Send info by TCP."""
        chunk_size = 16 * SLICE_SIZE
        total = len(data)
        sent = 0
        while sent < total:
            end = min(sent + chunk_size, total)
            sock.sendall(data[sent:end])
            sent = end

    def recv_data(self, sock):
        """Receive the TCP info."""
        socket.setdefaulttimeout(TIMEOUT)
        recv_data = sock.recv(TCP_BUFFER_SIZE)
        return recv_data


def create_tcp_client(host, port):
    """
    Create a TCP client instance for connecting to a specified server.

    Args:
        host (str): The hostname or IP address of the server.
        port (int): The port number on which the server is listening.

    Returns:
        TCPClient: An instance of the TCPClient class configured to connect to the specified server.
    """
    socket_client_obj = TCPClient(host, port)
    return socket_client_obj


def close_tcp_server():
    """Close tcp server."""
    connect_tcp_server_without_recv("train_end")


def get_backup_tcp_server(rank, moe_stride=0):
    """
    Get the host and port of the backup TCP server.

    Returns:
        tuple: (host, port) of the backup TCP server.
    """
    if not server or not backup_server:
        generate_server_hostip()
        get_backup_rank(moe_stride)
        print(server,backup_server,flush=True)
    host, port = backup_server[rank]
    return host, port


def get_current_tcp_server(rank, moe_stride=0):
    """
    Get the host and port of the current TCP server.

    Returns:
        tuple: (host, port) of the current TCP server.
    """
    if not server or not backup_server:
        generate_server_hostip()
        get_backup_rank(moe_stride)
        print(server,backup_server,flush=True)
    host, port = server[rank]
    return host, port


class PerceptionManager:
    """Singleton class to manage perception and checkpoint-related configuration."""
    _instance = None

    def __new__(cls, *args, **kwargs):
        """Ensure only one instance exists (singleton)."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize default pipeline and parallel configuration."""
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self.auto_trans_ckpt = False
        self.data_parallel = 1
        self.pipeline_stage = 1
        self.size_per_pipeline_stage = 1
        self.src_pipeline_stage = 1
        self.src_size_per_pipeline_stage = 1

    @classmethod
    def has_instance(cls):
        """Determine whether an instance has been created"""
        return cls._instance is not None

    def init(self, auto_trans_ckpt, data_parallel, pipeline_stage, size_per_pipeline_stage,
                 src_pipeline_stage=1, src_size_per_pipeline_stage=1):
        """
        Initialize the perception manager with pipeline and parallel configuration.

        Args:
            auto_trans_ckpt (bool): Whether automatic checkpoint transfer is enabled.
            data_parallel (int): Degree of data parallelism.
            pipeline_stage (int): Number of pipeline stages.
            size_per_pipeline_stage (int): Number of ranks per pipeline stage.
            src_pipeline_stage (int, optional): Source pipeline stage for backup. Defaults to 1.
            src_size_per_pipeline_stage (int, optional): Source size per pipeline stage. Defaults to 1.
        """
        self.auto_trans_ckpt = auto_trans_ckpt
        self.data_parallel = data_parallel
        self.pipeline_stage = pipeline_stage
        self.size_per_pipeline_stage = size_per_pipeline_stage
        self.src_pipeline_stage = src_pipeline_stage
        self.src_size_per_pipeline_stage = src_size_per_pipeline_stage

    def set_src_pipeline_info(self, src_pipeline_stage=1, src_size_per_pipeline_stage=1):
        """Set the source pipeline stage and size per stage."""
        self.src_pipeline_stage = src_pipeline_stage
        self.src_size_per_pipeline_stage = src_size_per_pipeline_stage

    def to_dict(self):
        """Convert current configuration to a dictionary."""
        return {
            "data_parallel": self.data_parallel,
            "pipeline_stage": self.pipeline_stage,
            "size_per_pipeline_stage": self.size_per_pipeline_stage,
            "auto_trans_ckpt": self.auto_trans_ckpt
        }

    def from_dict(self, value_dict):
        """Load configuration from a dictionary."""
        for k, v in value_dict.items():
            if hasattr(self, k):
                setattr(self, k, v)


def init_perception_manager(config):
    """
    Initialize the PerceptionManager instance using a configuration dictionary.

    Args:
        config (dict): Configuration dictionary containing 'auto_trans_ckpt' and 'parallel_config'.
    """
    auto_trans_ckpt = config["auto_trans_ckpt"]
    parallel_dict = config['parallel_config'].to_dict()
    data_parallel = parallel_dict["data_parallel"]
    pipeline_stage = parallel_dict["pipeline_stage"]

    rank_num_per_node = LOCAL_WORKER
    all_rank_num = get_group_size()
    node_num = all_rank_num // rank_num_per_node

    if node_num == 1:
        raise ValueError("The backup method between nodes requires that the number of nodes must be greater than 1.")

    size_per_pipeline_stage = all_rank_num // pipeline_stage
    perception = PerceptionManager()
    perception.init(auto_trans_ckpt, data_parallel, pipeline_stage, size_per_pipeline_stage)


class ColdHotExpertManager:
    """
    Singleton manager for cold-hot expert analysis and checkpoint state handling.

    It is responsible for analyzing expert activation statistics to
    identify hot experts in MoE models, pruning parameter or optimizer states
    for skipped experts during checkpoint saving, and restoring full expert
    parameters through inter-rank communication during checkpoint loading.

    It maintains rank- and node-level metadata to ensure consistency across
    distributed training and recovery workflows.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        """Create or return the singleton instance of ColdHotExpertManager."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """
        Initialize basic manager state.

        Full MoE-related initialization is deferred to the `enable` method.
        """
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self.enabled = False
        self.ranks_per_node = LOCAL_WORKER
        self.skipped_expert_flag = False
        self.stride = 0
        self.del_keys = None
        self.suffixes = [
            "mapping.weight", "mapping.bias",
            "projection.weight", "projection.bias"
        ]
        self.cumsum_name_cache = {}
        self.param_names_cache = {}

    def enable(self, moe_module_name, expert_num, hot_expert_num, ep, mp, num_layers, format):
        """
        Perform one-time initialization for MoE cold-hot expert management.

        Args:
            moe_module_name (str): Name of the MoE module.
            expert_num (int): Total number of experts.
            hot_expert_num (int): Number of hot experts to keep per block.
            ep (int): Expert parallel size.
            mp (int): Model parallel size.
        """
        if self.enabled:
            logger.warning("ColdHotExpertManager has already configured, skip init")
            return
        self.moe_module_name = moe_module_name
        self.expert_num = expert_num
        self.hot_expert_num = hot_expert_num
        self.ep = ep
        self.mp = mp
        self.num_layers = num_layers
        self.format = format
        pp = _get_auto_parallel_context("pipeline_stages")
        devices_per_stage = get_group_size() // pp
        dp = devices_per_stage // self.mp
        if dp % self.ep != 0:
            raise ValueError(
                f"For 'ColdHotExpertManager', the data parallel size {dp} must be divisible by "
                f"the expert parallel size {self.ep}."
            )
        self.skipped_expert_flag = devices_per_stage // self.mp == self.ep
        if self.skipped_expert_flag:
            self.stride = self.ranks_per_node
        else:
            self.stride = self.mp * self.ep
        self.enabled = True
        self.param_module_name = ".".join(moe_module_name.split(".")[-2:])
        for blk in range(self.num_layers):
            self.cumsum_name_cache[blk] = f"{self.param_module_name}.{blk}.output.router.router.cumsum_value"
            self.param_names_cache[blk] = [f"{self.param_module_name}.{blk}.output.mlp.{suf}"
                                           for suf in self.suffixes]

        self.rank_id = get_rank()
        rank_within_stage = self.rank_id % devices_per_stage
        node_idx_within_stage = rank_within_stage // self.ranks_per_node
        nodes_per_stage = devices_per_stage // self.ranks_per_node
        experts_per_node = expert_num // nodes_per_stage
        node_expert_start = node_idx_within_stage * experts_per_node
        node_expert_end = node_expert_start + experts_per_node
        self.node_expert_ids = list(range(node_expert_start, node_expert_end))
        self.node_idx = self.rank_id // self.ranks_per_node
        self.node_group_name = f"node_group_{self.node_idx}"
        node_group_ranks = list(range(self.node_idx * self.ranks_per_node, (self.node_idx + 1) * self.ranks_per_node))
        comm.create_group(self.node_group_name, node_group_ranks)
        logger.warning("ColdHotExpertManager init successful.")

    def get_all_force_keep_names(self):
        """Collect all parameter names and cumsum names that must be kept."""
        keep_names = set()
        if not self.enabled or self.format != "ckpt" or not self.skipped_expert_flag:
            return keep_names
        for blk in range(self.num_layers):
            param_names = self.param_names_cache.get(blk, [])
            keep_names.update(param_names)
        keep_names.update(self.cumsum_name_cache.values())
        return keep_names

    def _remove_mlp_optimizer_states(self, data_list):
        """Remove optimizer states related to skipped MLP experts."""
        if self.del_keys is None:
            self.del_keys = [k for k in data_list if ".mlp." in k and not k.startswith(self.param_module_name)]
            logger.warning(f"ColdHotExpertManager remove {len(self.del_keys)} optimizer-related states.")
        for key in self.del_keys:
            data_list.pop(key, None)

    def _analyze_hot_experts(self, data_dict, use_value2=False):
        """
        Analyze expert activation statistics to identify hot experts.

        Args:
            data_dict (dict): Dictionary containing expert activation tensors.
            use_value2 (bool, optional): Whether to use the second value in the tensor. Defaults to False.
        """
        expert_num = self.expert_num
        hot_expert_num = self.hot_expert_num
        node_expert_ids = self.node_expert_ids
        block_hot_experts = {}
        for blk in range(self.num_layers):
            cumsum_name = self.cumsum_name_cache[blk]
            if cumsum_name not in data_dict:
                continue
            value = data_dict[cumsum_name]
            arr = value[2].asnumpy() if use_value2 else value.asnumpy()
            arr = arr.reshape(-1)
            if arr.size != expert_num:
                arr = np.pad(arr[:expert_num], (0, max(0, expert_num - arr.size)))
            topk = np.argpartition(-arr,hot_expert_num)[:hot_expert_num].tolist()
            topk.sort()
            keep_indices = [i for i, eid in enumerate(topk) if eid not in node_expert_ids]
            block_hot_experts[blk] = {
                "topk": topk,
                "keep_indices": keep_indices,
                "param_names": self.param_names_cache[blk]
            }
        return block_hot_experts

    def _get_skipped_expert_data_list(self, data_list):
        """Prune parameter tensors for skipped experts during checkpoint saving."""
        hot_expert_num = self.hot_expert_num
        block_hot_experts = self._analyze_hot_experts(data_list, use_value2=True)
        for blk_info in block_hot_experts.values():
            keep_indices = blk_info["keep_indices"]
            param_names = blk_info["param_names"]
            if not keep_indices:
                for name in param_names:
                    tensor = data_list[name][2]
                    data_list[name][2] = tensor[(0,) * len(tensor.shape)]
            elif len(keep_indices) == hot_expert_num:
                continue
            else:
                for name in param_names:
                    tensor = data_list[name][2]
                    if tensor.ndim == 3:
                        data_list[name][2] = tensor[keep_indices, ...]
                    elif tensor.ndim == 4:
                        data_list[name][2] = tensor[:, keep_indices, :, :]

    def prepare_skipped_expert(self, data_list, get_length):
        """
        Prepare checkpoint data for cold-hot expert optimization before saving.

        Args:
            data_list (dict): Dictionary of parameter tensors.
            get_length (bool): Whether to just get stride info. Defaults to False.
        """
        s = time.time()
        if not self.enabled:
            return
        self._remove_mlp_optimizer_states(data_list)
        if get_length:
            connect_socket_server_without_recv(f"moe_stride{self.stride}{int(self.skipped_expert_flag)}")
        elif self.skipped_expert_flag and self.format == "ckpt":
            self._get_skipped_expert_data_list(data_list)
            logger.warning(f"ColdHotExpertManager prepare skipped expert time: {time.time() - s}")

    def _restore_expert_location(self, parameter_dict, keep_indices, param_names):
        """Restore the location of skipped experts in parameter tensors."""
        hot_expert_num = self.hot_expert_num
        if len(keep_indices) != 0 and len(keep_indices) != hot_expert_num:
            for name in param_names:
                tensor = parameter_dict[name].data
                k = len(keep_indices) - 1
                for i in reversed(range(hot_expert_num)):
                    if i in keep_indices:
                        if tensor.ndim == 3:
                            tensor[i] = tensor[k]
                        elif tensor.ndim == 4:
                            tensor[:, i, ...] = tensor[:, k, ...]
                        k -= 1

    def _broadcast_and_fill_expert_param(self, parameter_dict, param_names, expert_id, i, rank_expert_ids, src_rank):
        """
        Broadcast an expert's parameter tensor from source rank and fill into local tensor.

        Args:
            parameter_dict (dict): Dictionary of model parameters.
            param_names (list): Parameter names to update.
            expert_id (int): Global expert ID.
            i (int): Index of the expert in block top-k.
            rank_expert_ids (list): Expert IDs assigned to this rank.
            src_rank (int): Source rank to broadcast from.
        """
        for name in param_names:
            if expert_id in rank_expert_ids:
                ffn_name = name.replace(".mlp.", ".ffn.")
                ffn_tensor = parameter_dict[ffn_name].data
                local_idx = rank_expert_ids.index(expert_id)
                if ffn_tensor.ndim == 4:
                    tensor_to_broadcast = Tensor(ffn_tensor[:, local_idx, ...].asnumpy(), dtype=ffn_tensor.dtype)
                elif ffn_tensor.ndim == 3:
                    tensor_to_broadcast = Tensor(ffn_tensor[local_idx, ...].asnumpy(), dtype=ffn_tensor.dtype)
                else:
                    tensor_to_broadcast = Tensor(ffn_tensor.asnumpy(), dtype=ffn_tensor.dtype)
            else:
                tensor_template = parameter_dict[name].data
                if tensor_template.ndim == 4:
                    tensor_to_broadcast = Tensor(np.zeros_like(tensor_template[:, 0, ...]), dtype=tensor_template.dtype)
                elif tensor_template.ndim == 3:
                    tensor_to_broadcast = Tensor(np.zeros_like(tensor_template[0, ...]), dtype=tensor_template.dtype)
                else:
                    tensor_to_broadcast = Tensor(np.zeros_like(tensor_template), dtype=tensor_template.dtype)
            tensor_to_broadcast = comm.comm_func.broadcast(tensor_to_broadcast, src=src_rank,
                                                           group=self.node_group_name)
            tensor = parameter_dict[name].data
            if tensor.ndim == 4:
                tensor[:, i, ...] = tensor_to_broadcast
            elif tensor.ndim == 3:
                tensor[i, ...] = tensor_to_broadcast
            elif tensor.ndim in (2, 1):
                tensor[...] = tensor_to_broadcast

    def _restore_skipped_expert_data_list(self, parameter_dict):
        """
        Restore full expert parameters for skipped experts during checkpoint loading.

        Args:
            parameter_dict (dict): Dictionary of model parameters.
        """
        ranks_per_node = self.ranks_per_node
        rank_within_node = self.rank_id % ranks_per_node
        node_expert_ids = self.node_expert_ids
        experts_per_rank = len(self.node_expert_ids) // ranks_per_node
        rank_expert_ids = list(self.node_expert_ids[
            rank_within_node * experts_per_rank : (rank_within_node + 1) * experts_per_rank])

        block_hot_experts = self._analyze_hot_experts(parameter_dict, use_value2=False)
        for blk_info in block_hot_experts.values():
            topk = blk_info["topk"]
            keep_indices = blk_info["keep_indices"]
            param_names = blk_info["param_names"]
            self._restore_expert_location(parameter_dict, keep_indices, param_names)
            for i, expert_id in enumerate(topk):
                if expert_id not in node_expert_ids:
                    continue
                owner_rank_within_node = (expert_id - min(node_expert_ids)) // experts_per_rank
                src_rank = self.rank_id - rank_within_node + owner_rank_within_node
                self._broadcast_and_fill_expert_param(parameter_dict, param_names, expert_id,
                                                      i, rank_expert_ids, src_rank)

    def restore_cold_hot_expert_state(self, parameter_dict):
        """Restore skipped expert parameters for cold-hot expert checkpoints."""
        if not self.enabled or self.format != "ckpt" or not self.skipped_expert_flag:
            return

        s = time.time()
        self._restore_skipped_expert_data_list(parameter_dict)
        logger.warning(f"ColdHotExpertManager restore skipped expert cost time: {time.time() - s}")


def transformer_get_backup_rank_id(rank, is_src=False):
    """Return the paired backup rank ID for the given rank based on pipeline stage grouping."""
    perception = PerceptionManager()
    if not is_src:
        pipeline_group_size = perception.size_per_pipeline_stage
    else:
        pipeline_group_size = perception.src_size_per_pipeline_stage
    if 0 < pipeline_group_size < LOCAL_WORKER or pipeline_group_size == get_group_size():
        pipeline_group_size = LOCAL_WORKER
    if rank // pipeline_group_size % 2 == 0:
        return rank + pipeline_group_size
    return rank - pipeline_group_size


def decide_load_source(need_rank_id, is_src=False):
    """Decide where to load checkpoint data from: local node, local backup, or remote node."""
    local_work = LOCAL_WORKER
    cur_rank = get_rank()
    cur_node = cur_rank // local_work
    need_node = need_rank_id // local_work

    if cur_node == need_node:
        return 0
    backup_rank_of_need_rank = transformer_get_backup_rank_id(need_rank_id, is_src)
    node_where_backup_rank_of_need_rank = backup_rank_of_need_rank // local_work
    if node_where_backup_rank_of_need_rank == cur_node:
        return 1
    return 2


def save_transformed_ckpt(ckpt_dict, ckpt_length, specified_rank_id, crc_check):
    """Save transformed checkpoint bytes into shared memory with optional CRC verification."""
    if crc_check:
        ckpt_length += 17
        crc_num = 0

    shm_name = "transformed_memory_cache_" + str(specified_rank_id)
    share_mem = shared_memory.SharedMemory(create=True, size=ckpt_length, name=shm_name)

    start_index = 0
    for end_index, ckpt_bytes in ckpt_dict.items():
        share_mem.buf[start_index:end_index] = ckpt_bytes
        start_index = end_index
        if crc_check:
            crc_num = binascii.crc32(ckpt_bytes, crc_num)

    if crc_check:
        crc_info = "crc_num".encode() + crc_num.to_bytes(10, byteorder="big")
        share_mem.buf[-17:] = crc_info
    share_mem.close()


def unlink_by_shm(shm):
    """Safely unlink a shared memory object."""
    try:
        shm.unlink()
    except OSError as e:
        logger.error(f"Failed to release shared memory, the original use was {e}")


def unlink_backup_shared_memory(dst_rank=None):
    """Release backup shared memory associated with the given or current rank."""
    rank_id = get_rank()
    if dst_rank is not None:
        rank_id = dst_rank
    shm_file = os.path.join("/dev/shm", f"backup_memory_cache_{rank_id}")
    if os.path.exists(shm_file):
        connect_tcp_server_without_recv("unlink_shm")


def unlink_original_shared_memory(dst_rank=None):
    """Release original shared memory after checking whether it is still needed."""
    rank_id = get_rank()
    if dst_rank is not None:
        rank_id = dst_rank
    recv_length = connect_socket_server("get_length", rank_id)
    if recv_length != "0":
        connect_socket_server_without_recv("unlink_shm", rank_id)


def unlink_shm_after_transform():
    """Asynchronously clean up original and backup shared memory."""
    max_pool_workers = 2
    executor = ThreadPoolExecutor(max_workers=max_pool_workers)
    executor.submit(unlink_original_shared_memory)
    executor.submit(unlink_backup_shared_memory)
    executor.shutdown(wait=False)


def update_perception_manager_in_process(src_size_per_pipeline_stage):
    """Update PerceptionManager state within the current process."""
    perception = PerceptionManager()
    src_pipeline_stage = get_group_size() // src_size_per_pipeline_stage
    perception.set_src_pipeline_info(src_pipeline_stage, src_size_per_pipeline_stage)


def update_perception_manager_between_process():
    """Synchronize PerceptionManager state across processes via socket communication."""
    perception = PerceptionManager()
    perception_str = json.dumps(perception.to_dict())
    connect_socket_server_without_recv("trans" + perception_str)


def is_main_rank_per_node():
    """Check whether the current rank is the main rank within its node."""
    rank_id = get_rank()
    local_work = LOCAL_WORKER
    return rank_id % local_work == 0


def is_transform_by_memory_snapshot():
    """Check if transform by memory snapshot"""
    if PerceptionManager.has_instance() is not None:
        perception = PerceptionManager()
        return perception.auto_trans_ckpt
    return False


def transfer_strategy(specified_path=None):
    """Transfer checkpoint strategy files across nodes using socket-based communication."""
    rank_id = get_rank()
    rank_num_per_node = LOCAL_WORKER
    all_rank_num = get_group_size()
    port = 29500
    chunk_size = 4 * 1024 * 1024
    all_node_info_json_path = os.path.join(os.getenv("NODE_BACKUP_PATH"), "all_node_info.json")
    if specified_path is None:
        recv_dir = os.path.join(os.getcwd(), "output", "strategy")
        strategy_path = os.path.join(os.getcwd(), "output", "strategy", f"ckpt_strategy_rank_{rank_id}.ckpt")
    else:
        recv_dir = os.path.abspath(specified_path)
        strategy_path = os.path.join(os.path.abspath(specified_path), f"ckpt_strategy_rank_{rank_id}.ckpt")
        if not os.path.exists(strategy_path):
            raise FileNotFoundError(f"The given original strategy path {strategy_path} does not exist!")

    def start_server(bind_ip, save_dir, expected_clients, ready_event):
        start_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        start_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        start_server.bind((bind_ip, port))
        start_server.listen(expected_clients)
        ready_event.set()

        with ThreadPoolExecutor(max_workers=expected_clients) as pool:
            for _ in range(expected_clients):
                conn, _ = start_server.accept()
                pool.submit(_handle_client, conn, save_dir)
        start_server.close()

    def send_file(server_ip, file_path):
        for _ in range(50):
            try:
                sock = socket.create_connection((server_ip, port), timeout=2)
                break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            raise RuntimeError("connect retry failed")

        fname = os.path.basename(file_path)
        size = os.path.getsize(file_path)
        sock.sendall(struct.pack("!I", len(fname)))
        sock.sendall(fname.encode())
        sock.sendall(struct.pack("!Q", size))

        with open(file_path, "rb") as f:
            while True:
                data = f.read(chunk_size)
                if not data:
                    break
                sock.sendall(data)
        sock.close()

    def _handle_client(conn, save_dir):
        try:
            fname_len = struct.unpack("!I", conn.recv(4))[0]
            fname = conn.recv(fname_len).decode()
            file_size = struct.unpack("!Q", conn.recv(8))[0]
            recv_path = os.path.join(save_dir, fname)
            received = 0

            with open(recv_path, "wb") as f:
                while received < file_size:
                    chunk = conn.recv(min(chunk_size, file_size - received))
                    if not chunk:
                        break
                    f.write(chunk)
                    received += len(chunk)
        finally:
            conn.close()

    def load_rank_ip_map(json_path):
        with open(json_path, encoding="utf-8") as f:
            raw = json.load(f)

        rank_to_ip = {}
        for k, v in raw.items():
            rank = int(k.split(":")[1])
            ip = v.split(":")[1].strip()
            rank_to_ip[rank] = ip
        return rank_to_ip

    rank_to_ip = load_rank_ip_map(all_node_info_json_path)

    if is_main_rank_per_node():
        ready_event = Event()
        server_proc = Process(
            target=start_server,
            args=("0.0.0.0", recv_dir, rank_num_per_node, ready_event)
        )
        server_proc.start()
        ready_event.wait()
    comm.comm_func.barrier()

    node_id = rank_id // rank_num_per_node
    num_nodes = all_rank_num // rank_num_per_node
    target_ranks = []
    for other_node_id in range(num_nodes):
        if other_node_id != node_id:
            target_rank = other_node_id * rank_num_per_node
            target_ranks.append(target_rank)
    for dst_rank in target_ranks:
        remote_ip = rank_to_ip[dst_rank]
        send_file(remote_ip, strategy_path)

    if is_main_rank_per_node():
        server_proc.join()
    comm.comm_func.barrier()
