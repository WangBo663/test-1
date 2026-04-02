import struct
import os
import sys
import heapq
import tempfile
from multiprocessing import Pool, cpu_count
from pathlib import Path

# 配置：32位有符号整数，单个数4字节，格式符<i（小端）；无符号则改为<I
INT_FORMAT = "<i"
INT_BYTES = struct.calcsize(INT_FORMAT)

def read_batch(f, batch_size):
    """从二进制文件读取一个批次的32位整数，满足内存限制"""
    data = f.read(INT_BYTES * batch_size)
    # 解析为整数列表
    nums = struct.unpack(INT_FORMAT * (len(data) // INT_BYTES), data)
    return list(nums)

def write_batch(f, nums):
    """将整数列表写入二进制文件为32位格式"""
    data = struct.pack(INT_FORMAT * len(nums), *nums)
    f.write(data)

def sort_and_save_chunk(args):
    """子进程任务：排序单个分块并保存到临时文件，返回临时文件路径"""
    chunk_nums, temp_file_path = args
    chunk_nums.sort()  # 内部排序，O(m logm)，m≤batch_size
    with open(temp_file_path, "wb") as f:
        write_batch(f, chunk_nums)
    return temp_file_path

def split_and_parallel_sort(src_file, batch_size, temp_dir):
    """
    分块读取源文件 + 多进程并行排序 + 保存临时分块文件
    :return: 所有排好序的临时分块文件路径列表
    """
    chunk_paths = []
    chunk_idx = 0
    with open(src_file, "rb") as f:
        while True:
            # 按batch_size读取一个分块，内存控制核心
            nums = read_batch(f, batch_size)
            if not nums:
                break  # 读取完毕
            # 创建临时文件路径
            temp_path = os.path.join(temp_dir, f"chunk_{chunk_idx}.bin")
            chunk_paths.append(temp_path)
            # 封装子进程参数
            pool_args = (nums, temp_path)
            yield pool_args  # 生成器，避免一次性加载所有参数占内存
            chunk_idx += 1
    return chunk_paths

def multi_way_merge(chunk_paths, dst_file):
    """
    多路归并：用堆合并多个有序的二进制分块文件，写入目标文件
    堆的大小=分块数，严格控制内存占用
    """
    # 打开所有分块文件，创建文件迭代器
    file_handles = [open(path, "rb") for path in chunk_paths]
    heap = []

    # 初始化堆：每个分块取第一个数，存入(数值, 文件句柄, 偏移量)
    for fh in file_handles:
        first_data = fh.read(INT_BYTES)
        if first_data:
            num = struct.unpack(INT_FORMAT, first_data)[0]
            heapq.heappush(heap, (num, fh, INT_BYTES))  # 偏移量记录已读位置

    # 归并核心：不断取堆顶最小值，写入目标文件，再从对应文件补一个数到堆
    with open(dst_file, "wb") as dst_f:
        while heap:
            min_num, fh, offset = heapq.heappop(heap)
            # 写入最小值到目标文件
            write_batch(dst_f, [min_num])
            # 从当前文件读取下一个数
            next_data = fh.read(INT_BYTES)
            if next_data:
                next_num = struct.unpack(INT_FORMAT, next_data)[0]
                heapq.heappush(heap, (next_num, fh, offset + INT_BYTES))

    # 关闭所有文件句柄
    for fh in file_handles:
        fh.close()

def main(src_file, batch_size):
    """主函数：外部排序完整流程"""
    src_path = Path(src_file)
    if not src_path.exists():
        raise FileNotFoundError(f"源文件不存在：{src_file}")
    # 目标文件：同目录，原文件名+_sorted.bin
    dst_file = src_path.parent / f"{src_path.stem}_sorted{src_path.suffix}"

    # 1. 创建临时目录，存储分块排序后的小文件（自动清理）
    with tempfile.TemporaryDirectory() as temp_dir:
        # 2. 多进程并行处理分块排序：用cpu_count()获取所有核心
        core_num = cpu_count()
        with Pool(processes=core_num) as pool:
            # 生成器传参，避免内存溢出
            chunk_args = split_and_parallel_sort(src_file, batch_size, temp_dir)
            # 并行执行，获取所有分块文件路径
            chunk_paths = pool.map(sort_and_save_chunk, chunk_args)
        # 3. 多路归并所有有序分块，生成最终排序文件
        multi_way_merge(chunk_paths, dst_file)

    print(f"排序完成！目标文件：{dst_file.absolute()}")
    print(f"使用核心数：{core_num} | 单次内存限制：{batch_size} 个整数")

if __name__ == "__main__":
    # 命令行入参：python 脚本名.py 源二进制文件名 单次加载数量
    if len(sys.argv) != 3:
        print("使用方法：python binary_sort.py <源二进制文件名> <单次最大加载整数数量>")
        sys.exit(1)
    # 解析入参
    src_file = sys.argv[1]
    try:
        batch_size = int(sys.argv[2])
        if batch_size <= 0:
            raise ValueError
    except ValueError:
        print("错误：单次最大加载数量必须是正整数")
        sys.exit(1)
    # 执行主流程
    main(src_file, batch_size)
