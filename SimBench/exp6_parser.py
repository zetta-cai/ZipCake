import re
import csv
from pathlib import Path

def parse_kv_compression_log(log_file_path):
    """修复mistral_bf16的dietgpu遗漏问题：切换模型/日志结束时强制保存未完成的方法数据"""
    print("========== 开始解析日志 ==========")
    print(f"日志文件路径：{log_file_path}")
    print(f"文件是否存在：{Path(log_file_path).exists()}")
    
    parsed_data = []
    current_model = None
    current_method = None
    method_data = {
        "compress_offload_bw_gbs": None,
        "load_decomp_bw_gbs": None,
        "compress_offload_peak_gb": None,
        "load_decomp_peak_gb": None
    }

    # 正则模式（兼容空格/大小写）
    model_pattern = re.compile(r"Running for (\w+_\w+) with input root:", re.IGNORECASE)
    method_pattern = re.compile(r"==\s*(\w+(-\w+)?|[\w]+)\s*==")
    compress_offload_bw_pattern = re.compile(r"compress\+offload_ms:\s*\d+\.\d+\s*\|\s*bw\s*(\d+\.\d+)\s*GB/s", re.IGNORECASE)
    load_decomp_bw_pattern = re.compile(r"load\+decomp_ms:\s*\d+\.\d+\s*\|\s*bw\s*(\d+\.\d+)\s*GB/s", re.IGNORECASE)
    compress_offload_peak_pattern = re.compile(r"compress_offload_peak:\s*(\d+\.\d+)\s*GB\s*\(raw_kv:\s*\d+\.\d+\s*GB, overhead:\s*\d+\.\d+\s*GB\)", re.IGNORECASE)
    load_decomp_peak_pattern = re.compile(r"load_decomp_peak:\s*(\d+\.\d+)\s*GB\s*\(raw_kv:\s*\d+\.\d+\s*GB, overhead:\s*\d+\.\d+\s*GB\)", re.IGNORECASE)

    # 读取文件（兼容编码）
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        print(f"成功读取文件，共 {len(lines)} 行")
    except UnicodeDecodeError:
        with open(log_file_path, 'r', encoding='gbk') as f:
            lines = f.readlines()
        print(f"使用GBK编码读取文件，共 {len(lines)} 行")

    # 定义「保存当前方法数据」的通用函数（避免重复代码）
    def save_current_method():
        nonlocal current_model, current_method, method_data, parsed_data
        if current_model and current_method and current_method != "RAW KV" and all(method_data.values()):
            parsed_data.append({
                "model": current_model,
                "method": current_method,
                "compress_offload_bw_gbs": method_data["compress_offload_bw_gbs"],
                "load_decomp_bw_gbs": method_data["load_decomp_bw_gbs"],
                "compress_offload_peak_gb": method_data["compress_offload_peak_gb"],
                "load_decomp_peak_gb": method_data["load_decomp_peak_gb"]
            })
            print(f"[保存数据] {current_model} - {current_method}：{method_data}")
            # 重置临时数据（不重置current_model/current_method）
            method_data = {k: None for k in method_data.keys()}
        return

    # 逐行解析
    for line_num, line in enumerate(lines, 1):
        original_line = line
        line = line.strip()
        if not line:
            continue

        # 1. 匹配模型名（关键修复：切换模型前先保存当前方法数据）
        model_match = model_pattern.search(line)
        if model_match:
            # 切换模型前，保存上一个模型的最后一个方法数据
            save_current_method()
            
            current_model = model_match.group(1).strip()
            print(f"\n[行{line_num}] 匹配到模型：{current_model}")
            current_method = None
            method_data = {k: None for k in method_data.keys()}
            continue

        # 2. 匹配方法名（原逻辑保留）
        method_match = method_pattern.search(line)
        if method_match:
            # 匹配到新方法前，保存上一个方法数据
            save_current_method()
            
            current_method = method_match.group(1).strip()
            print(f"\n[行{line_num}] 匹配到方法：{current_method}（当前模型：{current_model}）")
            method_data = {k: None for k in method_data.keys()}
            continue

        # 3. 提取方法数据（仅非RAW KV）
        if current_method and current_method != "RAW KV":
            # 匹配压缩卸载带宽
            bw1_match = compress_offload_bw_pattern.search(line)
            if bw1_match:
                method_data["compress_offload_bw_gbs"] = bw1_match.group(1)
                print(f"[行{line_num}] 匹配到压缩卸载带宽：{bw1_match.group(1)} GB/s")
            
            # 匹配加载解压带宽
            bw2_match = load_decomp_bw_pattern.search(line)
            if bw2_match:
                method_data["load_decomp_bw_gbs"] = bw2_match.group(1)
                print(f"[行{line_num}] 匹配到加载解压带宽：{bw2_match.group(1)} GB/s")
            
            # 匹配压缩卸载峰值内存
            peak1_match = compress_offload_peak_pattern.search(line)
            if peak1_match:
                method_data["compress_offload_peak_gb"] = peak1_match.group(1)
                print(f"[行{line_num}] 匹配到压缩卸载峰值内存：{peak1_match.group(1)} GB")
            
            # 匹配加载解压峰值内存
            peak2_match = load_decomp_peak_pattern.search(line)
            if peak2_match:
                method_data["load_decomp_peak_gb"] = peak2_match.group(1)
                print(f"[行{line_num}] 匹配到加载解压峰值内存：{peak2_match.group(1)} GB")

    # 关键修复：日志结束时，保存最后一个未保存的方法数据（比如mistral_bf16的dietgpu）
    save_current_method()

    print(f"\n========== 解析结束 ==========")
    print(f"最终提取到 {len(parsed_data)} 条有效数据")
    return parsed_data

def write_to_csv(data, output_file_path):
    headers = [
        "model", "method", "compress_offload_bw_gbs", 
        "load_decomp_bw_gbs", "compress_offload_peak_gb", "load_decomp_peak_gb"
    ]
    
    with open(output_file_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=headers)
        writer.writeheader()
        writer.writerows(data)
    
    print(f"✅ CSV已写入：{output_file_path}")
    # 打印所有提取的数据（验证mistral_bf16的dietgpu是否存在）
    print("\n📊 所有提取的数据：")
    for row in data:
        if row["model"] == "mistral_bf16" and row["method"] == "dietgpu":
            print(f"   ✅ {row['model']} - {row['method']}：{row}")
        else:
            print(f"   {row['model']} - {row['method']}")

if __name__ == "__main__":
    # ========== 请修改为你的日志文件绝对路径 ==========
    LOG_FILE_PATH = "/home/jzcai/CompressTransformer/SimBench/exp6_bf16.log"
    OUTPUT_CSV_PATH = "exp6.csv"
    # =====================================================

    parsed_data = parse_kv_compression_log(LOG_FILE_PATH)
    if parsed_data:
        write_to_csv(parsed_data, OUTPUT_CSV_PATH)
    else:
        print("\n⚠️ 警告：仍未提取到数据！")