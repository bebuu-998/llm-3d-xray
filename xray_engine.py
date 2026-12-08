import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).parent
LOCAL_MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
SIBLING_MODEL_DIR = ROOT.parent / "llm-surgery" / "models" / "Qwen3-0.6B"
MODEL_REPO_ID = "Qwen/Qwen3-0.6B"


def resolve_model_dir() -> Path:
    if (LOCAL_MODEL_DIR / "config.json").exists():
        return LOCAL_MODEL_DIR
    if (SIBLING_MODEL_DIR / "config.json").exists():
        return SIBLING_MODEL_DIR
    return LOCAL_MODEL_DIR


class LLMXRayEngine:
    """Real-time 28-layer activation, attention, and mathematical telemetry extractor for Qwen3-0.6B."""

    def __init__(self, prefer_gpu: bool = True):
        self.prefer_gpu = prefer_gpu
        self.device: Any = torch.device("cpu")
        self.device_label: str = "CPU (FP32)"
        self.dtype = torch.float32
        self.tokenizer: Any = None
        self.model: Any = None
        self.num_layers: int = 28
        self.hidden_size: int = 1024
        self.num_heads: int = 16
        self.head_dim: int = 128

        self.stop_flag = threading.Event()
        self.generating: bool = False

        # Captured per forward pass
        self._capture: bool = False
        self._in_last: List[Optional[torch.Tensor]] = [None] * 28
        self._norm_tensors: List[Optional[torch.Tensor]] = [None] * 28
        self._rms_tensors: List[Optional[torch.Tensor]] = [None] * 28
        self._band_tensors: List[Optional[torch.Tensor]] = [None] * 28
        self._signed_tensors: List[Optional[torch.Tensor]] = [None] * 28
        self._hooks: List[Any] = []

    def _init_device(self) -> None:
        if self.prefer_gpu:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                self.dtype = torch.float16
                self.device_label = f"{torch.cuda.get_device_name(0).upper()} (CUDA)"
                return
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
                self.dtype = torch.float16
                self.device_label = "APPLE SILICON (MPS)"
                return
            try:
                import torch_directml

                if torch_directml.device_count() > 0:
                    dml_dev = torch_directml.device(0)
                    name = " ".join(torch_directml.device_name(0).replace("\x00", "").split())
                    t = torch.ones((16, 16), dtype=torch.float32, device=dml_dev)
                    _ = (t @ t).sum().item()
                    self.device = dml_dev
                    self.dtype = torch.float32
                    self.device_label = f"{name.upper()} (DML FP32)"
                    return
            except Exception as e:
                print(f"[WARN] DirectML unavailable ({e}); using CPU.")
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.device_label = "CPU (FP32)"

    def load(self, progress_cb: Optional[Callable[[str], None]] = None) -> None:
        t0 = time.perf_counter()
        self._init_device()
        model_dir = resolve_model_dir()
        if not (model_dir / "config.json").exists():
            if progress_cb:
                progress_cb(f"DOWNLOADING {MODEL_REPO_ID} (~1.5 GB)...")
            from huggingface_hub import snapshot_download

            model_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(MODEL_REPO_ID, local_dir=str(model_dir))

        if progress_cb:
            progress_cb(f"LOADING QWEN3-0.6B ON {self.device_label}...")

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=self.dtype,
            attn_implementation="eager",
            local_files_only=True,
        )
        try:
            self.model.to(self.device)
            self.model.eval()
            if progress_cb:
                progress_cb("WARMING UP KERNELS...")
            with torch.no_grad():
                dummy = torch.tensor([[self.tokenizer.eos_token_id or 1]], device=self.device)
                _ = self.model(input_ids=dummy, use_cache=False)
        except Exception as e:
            print(f"[WARN] GPU load/warmup failed ({e}); falling back to CPU FP32.", flush=True)
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            self.device_label = "CPU (FP32 FALLBACK)"
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                dtype=torch.float32,
                attn_implementation="eager",
                local_files_only=True,
            ).to(self.device)
            self.model.eval()

        cfg = self.model.config
        self.num_layers = len(self.model.model.layers)
        self.hidden_size = int(getattr(cfg, "hidden_size", 1024))
        self.num_heads = int(getattr(cfg, "num_attention_heads", 16))
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden_size // max(1, self.num_heads)))

        self._in_last = [None] * self.num_layers
        self._norm_tensors = [None] * self.num_layers
        self._rms_tensors = [None] * self.num_layers
        self._band_tensors = [None] * self.num_layers
        self._signed_tensors = [None] * self.num_layers
        self._register_hooks()

        elapsed = time.perf_counter() - t0
        if progress_cb:
            progress_cb(f"READY ON {self.device_label} ({elapsed:.1f}s)")

    def _register_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        for idx, layer in enumerate(self.model.model.layers):
            self._hooks.append(layer.register_forward_pre_hook(self._make_pre_hook(idx)))
            self._hooks.append(layer.register_forward_hook(self._make_post_hook(idx)))

    def _make_pre_hook(self, idx: int):
        def hook(module, args):
            if self._capture and args and torch.is_tensor(args[0]):
                self._in_last[idx] = args[0][:, -1, :].detach()
        return hook

    def _make_post_hook(self, idx: int):
        def hook(module, args, output):
            if not self._capture:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            out_last = hidden[0, -1, :].detach().float()
            in_last = self._in_last[idx]
            if in_last is not None:
                in_vec = in_last[0].float()
                diff = out_last - in_vec
                self._rms_tensors[idx] = torch.sqrt((in_vec * in_vec).mean() + 1e-6)
            else:
                diff = out_last
                self._rms_tensors[idx] = torch.sqrt((out_last * out_last).mean() + 1e-6)

            self._norm_tensors[idx] = torch.sqrt((diff * diff).sum() + 1e-12)
            # 16 energy bands (mean abs) + 16 real signed neuron values (mean signed per 64-dim block)
            reshaped = diff.view(16, -1)
            self._band_tensors[idx] = reshaped.abs().mean(dim=1)
            self._signed_tensors[idx] = reshaped.mean(dim=1)
        return hook

    def _collect_telemetry(self) -> tuple[List[float], List[float], List[List[float]], List[List[float]]]:
        norms = torch.stack(
            [t if t is not None else torch.tensor(0.0, device=self.device) for t in self._norm_tensors]
        ).detach().cpu().tolist()
        rms_vals = torch.stack(
            [t if t is not None else torch.tensor(0.0, device=self.device) for t in self._rms_tensors]
        ).detach().cpu().tolist()
        bands = torch.stack(
            [t if t is not None else torch.zeros(16, device=self.device) for t in self._band_tensors]
        ).detach().cpu()
        signed = torch.stack(
            [t if t is not None else torch.zeros(16, device=self.device) for t in self._signed_tensors]
        ).detach().cpu().tolist()

        row_max = bands.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        bands_norm = (bands / row_max).tolist()
        return (
            [round(float(v), 2) for v in norms],
            [round(float(v), 3) for v in rms_vals],
            [[round(float(x), 3) for x in row] for row in bands_norm],
            [[round(float(x), 2) for x in row] for row in signed],
        )

    def stop(self) -> None:
        self.stop_flag.set()

    def _sample(self, logits: torch.Tensor, generated_ids: List[int], temperature: float = 0.55) -> tuple[int, Dict[str, Any]]:
        logits_cpu = torch.nan_to_num(logits.detach().float().cpu(), nan=-1e9, posinf=1e4, neginf=-1e9)
        if generated_ids:
            for tid in set(generated_ids[-48:]):
                val = logits_cpu[tid]
                logits_cpu[tid] = val / 1.12 if val > 0 else val * 1.12

        temp = max(0.05, temperature)
        scaled = logits_cpu / temp
        probs = F.softmax(scaled, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        p_sum = probs.sum()
        if not torch.isfinite(p_sum) or p_sum <= 0:
            next_id = int(torch.argmax(logits_cpu).item())
            tok_str = self.tokenizer.decode([next_id], skip_special_tokens=False).replace("\n", "\\n")
            return next_id, {
                "candidates": [{"id": next_id, "token": tok_str, "logit": 0.0, "prob": 100.0, "picked": True}],
                "temp": temp,
                "z_max": 0.0,
                "picked_id": next_id,
                "picked_token": tok_str,
                "picked_prob": 100.0,
                "picked_logit": 0.0,
                "entropy": 0.0,
            }
        probs = probs / p_sum

        top_p, top_i = torch.topk(probs, k=5)
        sorted_p, sorted_i = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        sorted_p[cum - sorted_p > 0.9] = 0.0
        sorted_p = sorted_p.clamp(min=0.0)
        s = sorted_p.sum()
        if not torch.isfinite(s) or s <= 0:
            next_id = int(top_i[0].item())
        else:
            sorted_p = sorted_p / s
            next_id = int(sorted_i[torch.multinomial(sorted_p, 1)].item())

        # Shannon entropy of output distribution (bits) over top-64
        tp64 = torch.topk(probs, k=64).values.clamp(min=1e-12)
        vocab_entropy = float(-(tp64 * torch.log2(tp64)).sum().item())

        candidates = []
        picked_in_top5 = False
        for p_val, tid in zip(top_p.tolist(), top_i.tolist()):
            is_picked = tid == next_id
            if is_picked:
                picked_in_top5 = True
            candidates.append({
                "id": int(tid),
                "token": self.tokenizer.decode([tid], skip_special_tokens=False).replace("\n", "\\n"),
                "logit": round(float(logits_cpu[tid].item()), 2),
                "prob": round(float(p_val) * 100.0, 1),
                "picked": is_picked,
            })

        picked_tok = self.tokenizer.decode([next_id], skip_special_tokens=False).replace("\n", "\\n")
        picked_prob = round(float(probs[next_id].item()) * 100.0, 1)
        picked_logit = round(float(logits_cpu[next_id].item()), 2)
        if not picked_in_top5:
            candidates[-1] = {
                "id": int(next_id),
                "token": picked_tok,
                "logit": picked_logit,
                "prob": picked_prob,
                "picked": True,
            }

        return next_id, {
            "candidates": candidates,
            "temp": temp,
            "z_max": round(float(logits_cpu[int(top_i[0].item())].item()), 2),
            "picked_id": int(next_id),
            "picked_token": picked_tok,
            "picked_prob": picked_prob,
            "picked_logit": picked_logit,
            "entropy": round(vocab_entropy, 2),
        }

    @torch.no_grad()
    def generate_stream(self, prompt: str, max_tokens: int = 160, temperature: float = 0.55):
        self.stop_flag.clear()
        self.generating = True

        messages = [
            {"role": "system", "content": "You are Qwen3-0.6B. Give clear, concise answers."},
            {"role": "user", "content": prompt},
        ]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = self.tokenizer(formatted, return_tensors="pt").input_ids.to(self.device)
        all_prompt_ids = input_ids[0].tolist()

        prompt_only_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        visible_start = max(0, len(all_prompt_ids) - len(prompt_only_ids) - 4)
        for s_idx in range(len(all_prompt_ids) - len(prompt_only_ids) + 1):
            if all_prompt_ids[s_idx : s_idx + len(prompt_only_ids)] == prompt_only_ids:
                visible_start = s_idx
                break

        visible_tokens = [
            self.tokenizer.decode([tid], skip_special_tokens=False)
            for tid in all_prompt_ids[visible_start : visible_start + len(prompt_only_ids)]
        ]
        prompt_end_offset = len(all_prompt_ids)

        eos_ids = {self.tokenizer.eos_token_id}
        cfg_eos = getattr(self.model.config, "eos_token_id", None)
        if isinstance(cfg_eos, list):
            eos_ids.update(cfg_eos)
        elif cfg_eos is not None:
            eos_ids.add(cfg_eos)

        past_kv = DynamicCache()
        generated_ids: List[int] = []
        prev_text = ""

        self._capture = True
        t_pre = time.perf_counter()
        out = self.model(input_ids=input_ids, past_key_values=past_kv, use_cache=True, output_attentions=False)
        prefill_ms = round((time.perf_counter() - t_pre) * 1000.0, 1)
        logits = out.logits[0, -1, :]
        norms, rms_vals, bands, signed = self._collect_telemetry()

        yield {
            "type": "prefill",
            "prefill_ms": prefill_ms,
            "prompt_tokens": visible_tokens,
            "norms": norms,
            "rms": rms_vals,
            "bands": bands,
            "signed": signed,
            "arch": {
                "num_layers": self.num_layers,
                "hidden_size": self.hidden_size,
                "num_heads": self.num_heads,
                "head_dim": self.head_dim,
                "sqrt_dk": round(math.sqrt(self.head_dim), 2),
            },
        }

        t_gen = time.perf_counter()
        try:
            for step in range(1, max_tokens + 1):
                if self.stop_flag.is_set():
                    break

                next_id, sample_info = self._sample(logits, generated_ids, temperature=temperature)
                if next_id in eos_ids:
                    break

                generated_ids.append(next_id)
                full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                piece = full_text[len(prev_text):]
                prev_text = full_text

                next_tensor = torch.tensor([[next_id]], device=self.device)
                out = self.model(
                    input_ids=next_tensor,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_attentions=True,
                )
                logits = out.logits[0, -1, :]
                norms, rms_vals, bands, signed = self._collect_telemetry()

                p_slice_end = visible_start + len(prompt_only_ids)
                g_start = prompt_end_offset
                g_end = prompt_end_offset + len(generated_ids)

                layer_attns: List[List[float]] = []
                layer_entropies: List[float] = []
                for a in out.attentions:
                    row = a[0, :, -1, :].detach().float().mean(dim=0)
                    p_w = row[visible_start:p_slice_end]
                    g_w = row[g_start:g_end]
                    cat = torch.cat([p_w, g_w], dim=0).clamp(min=0.0)
                    s = cat.sum()
                    if s > 1e-8:
                        cat = cat / s
                    ent = float(-(cat.clamp(min=1e-12) * torch.log2(cat.clamp(min=1e-12))).sum().item())
                    layer_entropies.append(round(ent, 2))
                    layer_attns.append([round(float(x), 3) for x in cat.cpu().tolist()])

                avg_t = torch.tensor(layer_attns[12:26], dtype=torch.float32).mean(dim=0)
                avgs = avg_t.sum()
                if avgs > 1e-8:
                    avg_t = avg_t / avgs
                avg_attn = [round(float(x), 3) for x in avg_t.tolist()]
                avg_ent = round(float(-(avg_t.clamp(min=1e-12) * torch.log2(avg_t.clamp(min=1e-12))).sum().item()), 2)

                elapsed = max(0.001, time.perf_counter() - t_gen)
                tps = round(step / elapsed, 1)

                yield {
                    "type": "token",
                    "step": step,
                    "seq_len": int(prompt_end_offset + len(generated_ids)),
                    "text": piece,
                    "tps": tps,
                    "norms": norms,
                    "rms": rms_vals,
                    "bands": bands,
                    "signed": signed,
                    "attn_avg": avg_attn,
                    "attn_layers": layer_attns,
                    "attn_entropy_avg": avg_ent,
                    "attn_entropy_layers": layer_entropies,
                    "sample": sample_info,
                }
        finally:
            self._capture = False
            self.generating = False
            yield {"type": "done", "tokens": len(generated_ids)}
