import argparse
import glob
import os
import time
from typing import Any, List, Tuple

import torch

# ==========================================
# nvcomp import
# ==========================================
try:
	import nvidia.nvcomp as nvcomp
	NVCOMP_AVAILABLE = True
except ImportError:
	try:
		import nvcomp_compressor
		if nvcomp_compressor._NVCOMP_AVAILABLE:
			nvcomp = nvcomp_compressor._nvcomp
			NVCOMP_AVAILABLE = True
		else:
			NVCOMP_AVAILABLE = False
	except ImportError:
		NVCOMP_AVAILABLE = False
		print("Warning: nvcomp not found.")

# ==========================================
# DietGPU import (CompactKV backend)
# ==========================================
try:
	from exp2_bench_compact_kv_tuning import load_dietgpu_library, DietGPUCompressor
	DIETGPU_AVAILABLE = True
except Exception:
	DIETGPU_AVAILABLE = False


_HAS_PRINTED_SHAPE = False


def analyze_tensor_shape(tensor: torch.Tensor, name: str = "tensor") -> None:
	shape = tensor.shape
	dtype = tensor.dtype
	print(f"[{name}] Shape: {shape} | Dtype: {dtype}")


def load_kv_chunk(path: str, device: torch.device) -> torch.Tensor:
	global _HAS_PRINTED_SHAPE
	item = torch.load(path, map_location="cpu")
	if isinstance(item, dict) and "kv_2ltd" in item:
		kv = item["kv_2ltd"]
	else:
		kv = item

	if not _HAS_PRINTED_SHAPE:
		analyze_tensor_shape(kv, f"Sample Chunk: {os.path.basename(path)}")
		_HAS_PRINTED_SHAPE = True

	if not kv.is_contiguous():
		kv = kv.contiguous()
	return kv.to(device)


def _split_by_layer_group(tensor: torch.Tensor, layer_group_size: int) -> Tuple[List[torch.Tensor], List[int]]:
	if layer_group_size == -1 or layer_group_size <= 0:
		return [tensor], [0]

	if tensor.dim() == 3:
		L = tensor.shape[0]
		units = []
		group_ids = []
		gid = 0
		for l_start in range(0, L, layer_group_size):
			sub = tensor[l_start:min(l_start + layer_group_size, L)].contiguous()
			units.append(sub)
			group_ids.append(gid)
			gid += 1
		return units, group_ids

	if tensor.dim() == 4:
		L = tensor.shape[1]
		units = []
		group_ids = []
		gid = 0
		for l_start in range(0, L, layer_group_size):
			sub = tensor[:, l_start:min(l_start + layer_group_size, L), :, :].contiguous()
			units.append(sub)
			group_ids.append(gid)
			gid += 1
		return units, group_ids

	return [tensor], [0]


def _split_by_token(tensor: torch.Tensor, token_split_size: int) -> List[torch.Tensor]:
	if token_split_size <= 0:
		return [tensor]

	if tensor.dim() == 4:
		t_dim = 2
	elif tensor.dim() == 3:
		t_dim = 1
	elif tensor.dim() == 2:
		t_dim = 0
	else:
		return [tensor]

	T = tensor.shape[t_dim]
	if T <= token_split_size:
		return [tensor]

	units = []
	for t_start in range(0, T, token_split_size):
		sl = [slice(None)] * tensor.dim()
		sl[t_dim] = slice(t_start, min(t_start + token_split_size, T))
		units.append(tensor[tuple(sl)].contiguous())
	return units


def split_kv_units(
	tensor: torch.Tensor,
	layer_group_size: int,
	token_split_size: int,
	kv_mode: str,
) -> Tuple[List[torch.Tensor], List[int]]:
	units: List[torch.Tensor] = []
	group_ids: List[int] = []

	if tensor.dim() == 4 and tensor.shape[0] == 2:
		if kv_mode == "separate":
			k, v = tensor[0], tensor[1]
			k_units, k_gids = _split_by_layer_group(k, layer_group_size)
			v_units, v_gids = _split_by_layer_group(v, layer_group_size)

			for u, gid in zip(k_units, k_gids):
				for t_unit in _split_by_token(u, token_split_size):
					units.append(t_unit)
					group_ids.append(gid)
			for u, gid in zip(v_units, v_gids):
				for t_unit in _split_by_token(u, token_split_size):
					units.append(t_unit)
					group_ids.append(gid)
		else:
			comb_units, comb_gids = _split_by_layer_group(tensor, layer_group_size)
			for u, gid in zip(comb_units, comb_gids):
				for t_unit in _split_by_token(u, token_split_size):
					units.append(t_unit)
					group_ids.append(gid)
	else:
		base_units, base_gids = _split_by_layer_group(tensor, layer_group_size)
		for u, gid in zip(base_units, base_gids):
			for t_unit in _split_by_token(u, token_split_size):
				units.append(t_unit)
				group_ids.append(gid)

	return units, group_ids


def _format_bytes(num_bytes: int) -> str:
	size = float(num_bytes)
	for unit in ["B", "KB", "MB", "GB", "TB"]:
		if size < 1024 or unit == "TB":
			return f"{size:.2f}{unit}"
		size /= 1024
	return f"{size:.2f}TB"


class NvcompBatchCompressor:
	def __init__(self, algorithm: str, data_type: str):
		self.algorithm_name = algorithm.lower()
		self.data_type = data_type
		self.codec = None

		if NVCOMP_AVAILABLE:
			algo_map = {
				"ans": "ANS",
				"gdeflate": "GDeflate",
				"lz4": "LZ4",
				"snappy": "Snappy",
				"zstd": "Zstd",
				"bitcomp": "Bitcomp",
				"cascaded": "Cascaded",
			}
			algo_str = algo_map.get(self.algorithm_name, "ANS")
			options = {"data_type": data_type} if data_type else {}
			print(f"Initializing Codec {algo_str} with options: {options}")
			self.codec = nvcomp.Codec(algorithm=algo_str, **options)

	def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[List[Any], float]:
		if not self.codec or not tensors:
			return [], 0.0

		keep_alive = []
		torch.cuda.synchronize()
		start = time.perf_counter()

		inputs_u8 = [t.contiguous().view(torch.uint8) for t in tensors]
		keep_alive.append(inputs_u8)

		try:
			if len(inputs_u8) == 1:
				encoded = self.codec.encode(nvcomp.as_array(inputs_u8[0]))
				results = [encoded]
			else:
				nv_arrays = [nvcomp.as_array(x) for x in inputs_u8]
				results = self.codec.encode(nv_arrays)
		finally:
			torch.cuda.synchronize()
			del keep_alive

		end = time.perf_counter()
		return results, (end - start) * 1000.0

	def decode_list(self, encoded_list: List[Any]) -> Tuple[List[Any], float]:
		if not self.codec or not encoded_list:
			return [], 0.0

		torch.cuda.synchronize()
		start = time.perf_counter()

		if len(encoded_list) == 1:
			decoded = self.codec.decode(encoded_list[0])
			decoded_list = [decoded]
		else:
			decoded_list = self.codec.decode(encoded_list)

		torch.cuda.synchronize()
		end = time.perf_counter()
		return decoded_list, (end - start) * 1000.0


class DietGPUBatchCompressor:
	def __init__(self):
		if not DIETGPU_AVAILABLE:
			raise RuntimeError("DietGPU not available")
		load_dietgpu_library()
		self.compressor = DietGPUCompressor()

	def compress_batch(self, tensors: List[torch.Tensor]) -> Tuple[List[Any], float]:
		return self.compressor.compress_batch(tensors)

	def decode_list(self, encoded_list: List[Any], shapes: List[torch.Size], dtype: torch.dtype) -> Tuple[List[Any], float]:
		return self.compressor.decompress_batch(encoded_list, shapes, dtype)


class Stats:
	def __init__(self, name: str):
		self.name = name
		self.comp_time_ms = 0.0
		self.unit_decomp_time_ms = 0.0
		self.total_units = 0
		self.total_bytes = 0
		self.unit_fail = 0

	def __str__(self) -> str:
		comp_bw = 0.0 if self.comp_time_ms <= 0 else (self.total_bytes / 1e9) / (self.comp_time_ms / 1000.0)
		decomp_bw = 0.0 if self.unit_decomp_time_ms <= 0 else (self.total_bytes / 1e9) / (self.unit_decomp_time_ms / 1000.0)
		return (
			f"{self.name:<36} | Units: {self.total_units} | "
			f"Comp: {self.comp_time_ms:8.2f} ms ({comp_bw:6.2f} GB/s) | "
			f"UnitDecomp: {self.unit_decomp_time_ms:8.2f} ms ({decomp_bw:6.2f} GB/s) "
			f"(fail {self.unit_fail}) | Bytes: {_format_bytes(self.total_bytes)}"
		)


def run_exp(
	chunks: List[torch.Tensor],
	layer_group_size: int,
	token_split_size: int,
	kv_mode: str,
	nvcomp_algos: List[str],
	nvcomp_data_type: str,
	nvcomp_decode_type: str,
	decode_batch_size: int,
	run_dietgpu: bool,
) -> None:
	device = torch.device("cuda:0")

	if NVCOMP_AVAILABLE:
		for algo in nvcomp_algos:
			compressor = NvcompBatchCompressor(algo, nvcomp_data_type)
			stats = Stats(f"NVCOMP_{algo.upper()}")
			group_encoded: dict[int, List[Any]] = {}

			for chunk in chunks:
				units, unit_gids = split_kv_units(chunk, layer_group_size, token_split_size, kv_mode)
				if not units:
					continue

				units_gpu = [u.to(device) for u in units]
				encoded_list, comp_ms = compressor.compress_batch(units_gpu)

				stats.comp_time_ms += comp_ms
				stats.total_units += len(units_gpu)
				stats.total_bytes += sum(u.numel() * u.element_size() for u in units_gpu)

				for enc, gid in zip(encoded_list, unit_gids):
					group_encoded.setdefault(gid, []).append(enc)

				del units_gpu, encoded_list
				torch.cuda.empty_cache()

			try:
				decode_start = time.perf_counter()
				for gid in sorted(group_encoded.keys()):
					items = group_encoded[gid]
					for i in range(0, len(items), decode_batch_size):
						batch = items[i:i + decode_batch_size]
						if len(batch) == 1:
							compressor.codec.decode(batch[0], data_type=nvcomp_decode_type)
						else:
							compressor.codec.decode(batch, data_type=nvcomp_decode_type)
				torch.cuda.synchronize()
				decode_end = time.perf_counter()
				stats.unit_decomp_time_ms += (decode_end - decode_start) * 1000.0
			except Exception as e:
				stats.unit_fail += 1
				print(f"NVCOMP grouped decode failed: {e}")

			print(stats)
	else:
		print("NVCOMP not available, skipping NVCOMP test.")

	if run_dietgpu:
		if not DIETGPU_AVAILABLE:
			print("DietGPU not available, skipping CompactKV backend test.")
		else:
			compressor = DietGPUBatchCompressor()
			stats = Stats("DietGPU_UNIT")
			group_encoded: dict[int, List[Any]] = {}
			group_shapes: dict[int, List[torch.Size]] = {}

			for chunk in chunks:
				units, unit_gids = split_kv_units(chunk, layer_group_size, token_split_size, kv_mode)
				if not units:
					continue

				units_gpu = [u.to(device) for u in units]
				encoded_list, comp_ms = compressor.compress_batch(units_gpu)

				stats.comp_time_ms += comp_ms
				stats.total_units += len(units_gpu)
				stats.total_bytes += sum(u.numel() * u.element_size() for u in units_gpu)

				full_shapes = [u.shape for u in units_gpu]
				for enc, gid, shape in zip(encoded_list, unit_gids, full_shapes):
					group_encoded.setdefault(gid, []).append(enc)
					group_shapes.setdefault(gid, []).append(shape)

				del units_gpu, encoded_list
				torch.cuda.empty_cache()

			try:
				decode_start = time.perf_counter()
				for gid in sorted(group_encoded.keys()):
					items = group_encoded[gid]
					shapes = group_shapes[gid]
					for i in range(0, len(items), decode_batch_size):
						batch = items[i:i + decode_batch_size]
						batch_shapes = shapes[i:i + decode_batch_size]
						compressor.decode_list(batch, batch_shapes, chunks[0].dtype)
				torch.cuda.synchronize()
				decode_end = time.perf_counter()
				stats.unit_decomp_time_ms += (decode_end - decode_start) * 1000.0
			except Exception as e:
				stats.unit_fail += 1
				print(f"DietGPU grouped decode failed: {e}")

			print(stats)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--data-roots", nargs="+", required=True)
	parser.add_argument("--limit-chunks", type=int, default=16)
	parser.add_argument("--chunk-size", type=int, default=256)
	parser.add_argument("--batch-size", type=int, default=32, help="Decode batch size within each layer group")
	parser.add_argument("--layer-group", type=int, default=1)
	parser.add_argument("--token-split", type=int, default=-1)
	parser.add_argument("--kv-mode", type=str, default="separate", choices=["separate", "combined"])
	parser.add_argument("--nvcomp-algos", type=str, default="ANS", help="Comma sep algos")
	parser.add_argument("--nvcomp-data-type", type=str, default="<f2", help="nvCOMP encode data_type, e.g. <f2")
	parser.add_argument("--nvcomp-decode-type", type=str, default="|u1", help="nvCOMP decode data_type, default |u1")
	parser.add_argument("--skip-dietgpu", action="store_true")

	args = parser.parse_args()

	nvcomp_algos = [x.strip() for x in args.nvcomp_algos.split(",") if x.strip() != ""]

	files = []
	for root in args.data_roots:
		f = sorted(glob.glob(os.path.join(root, "*", "chunk_*.pt")))
		if not f:
			f = sorted(glob.glob(os.path.join(root, "chunk_*.pt")))
		files.extend(f)

	if not files:
		print("No files found.")
		return

	chunks_cpu = []
	for f in files:
		if len(chunks_cpu) >= args.limit_chunks:
			break
		try:
			kv = load_kv_chunk(f, torch.device("cpu"))
			if args.chunk_size > 0 and kv.dim() == 4 and kv.shape[0] == 2:
				T = kv.shape[2]
				for i in range(0, T, args.chunk_size):
					end = min(i + args.chunk_size, T)
					if end <= i:
						continue
					sub = kv[:, :, i:end, :].contiguous()
					chunks_cpu.append(sub)
					if len(chunks_cpu) >= args.limit_chunks:
						break
			elif args.chunk_size > 0 and kv.dim() == 3:
				T = kv.shape[1]
				for i in range(0, T, args.chunk_size):
					end = min(i + args.chunk_size, T)
					if end <= i:
						continue
					sub = kv[:, i:end, :].contiguous()
					chunks_cpu.append(sub)
					if len(chunks_cpu) >= args.limit_chunks:
						break
			else:
				chunks_cpu.append(kv)
		except Exception as e:
			print(f"Error loading {f}: {e}")

	if not chunks_cpu:
		print("No chunks loaded.")
		return

	print("=" * 60)
	print("EXP5 UNIT DECOMPRESSION BENCH")
	print(f"Chunks: {len(chunks_cpu)} | LayerGroup: {args.layer_group} | TokenSplit: {args.token_split}")
	print(f"KV Mode: {args.kv_mode} | Decode: group-batched (bs={args.batch_size})")
	print("=" * 60)

	run_exp(
		chunks=chunks_cpu,
		layer_group_size=args.layer_group,
		token_split_size=args.token_split,
		kv_mode=args.kv_mode,
		nvcomp_algos=nvcomp_algos,
		nvcomp_data_type=args.nvcomp_data_type,
		nvcomp_decode_type=args.nvcomp_decode_type,
		decode_batch_size=args.batch_size,
		run_dietgpu=not args.skip_dietgpu,
	)


if __name__ == "__main__":
	if torch.cuda.is_available():
		torch.cuda.init()
	main()