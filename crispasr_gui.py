# -*- coding: utf-8 -*-
"""
crispasr 图形界面 (tkinter)
- 扫描 models 目录中的模型，自动匹配后端 / 对齐器 / VAD
- 支持导入外部 crispasr.exe；ASR / TTS / VAD / 分词器 / 对齐器 / 翻译模型可在「模型管理」中在线下载或导入外部文件
- 批量处理媒体文件（音频/视频），统一用 ffmpeg 预处理为 16kHz/单声道/16-bit WAV 再识别（不分割，直接整段识别）
- 声音克隆参考音频同样自动用 ffmpeg 归一化为标准 WAV（修复 24-bit/48k/立体声导致 bake voice 失败）
- 「字幕转写」可选：识别完成后自动翻译字幕（生成 .zh.srt）
- 「字幕翻译」选项卡：批量添加 SRT 字幕，用大模型翻译（本地 crispasr 翻译服务 / 远程 API，OpenAI 兼容）
- 「实时翻译」选项卡：两段式实时管线（crispasr 麦克风流式 ASR → 固定 Hy-MT3-1.8B 翻译），支持选择麦克风，双栏实时预览原文与译文
- 字幕转写的任务列表也支持 .srt 字幕文件：按「仅翻译」处理（不识别），直接生成 .zh.srt
"""

import os
import sys
import json
import socket
import time
import re
import subprocess
import threading
import shutil
import tempfile
import queue
import urllib.request
import urllib.error
import urllib.parse

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font as tkfont, simpledialog

# ---------------------------------------------------------------------------
# 基础路径
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))          # crispasr 目录
EXE_PATH = os.path.join(APP_DIR, "crispasr.exe")
MODELS_DIR = os.path.join(APP_DIR, "models")
CONFIG_PATH = os.path.join(APP_DIR, "gui_config.json")

# 模型在线下载源（国内网络连不上 huggingface.co 时切换为 hf-mirror.com）
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
HF_ENDPOINTS = [DEFAULT_HF_ENDPOINT, "https://hf-mirror.com"]
# crispasr 内置的 VAD 预设名（-vm 直接传名称，不需要模型文件）
VAD_PRESETS = ["auto", "silero", "firered", "marblenet", "webrtc", "whisper-vad"]
# 模型文件扩展名
MODEL_EXTS = (".gguf", ".bin")

# 音频文件：crispasr 原生/内置解码器支持
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac",
              ".opus", ".webm", ".wma", ".aiff", ".ape", ".wv"}
# 常见视频扩展名：需先用 ffmpeg 抽音频
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".wmv", ".ts",
              ".m2ts", ".mts", ".3gp", ".m4v", ".mpg", ".mpeg", ".webm"}
# 支持批量添加的媒体扩展名
MEDIA_EXTS = AUDIO_EXTS | VIDEO_EXTS

# 语言列表（qwen3-asr 支持 30+ 语言，此处列出常用项）
LANGUAGES = [
    ("自动检测", "auto"),
    ("中文", "zh"),
    ("英语", "en"),
    ("日语", "ja"),
    ("韩语", "ko"),
    ("法语", "fr"),
    ("德语", "de"),
    ("西班牙语", "es"),
    ("葡萄牙语", "pt"),
    ("意大利语", "it"),
    ("俄语", "ru"),
    ("荷兰语", "nl"),
    ("阿拉伯语", "ar"),
    ("印地语", "hi"),
    ("粤语", "yue"),
]

# 声音克隆目标/源语言
CLONE_LANGS = [
    ("自动", ""),
    ("中文", "zh"),
    ("英语", "en"),
    ("日语", "ja"),
    ("韩语", "ko"),
    ("德语", "de"),
    ("法语", "fr"),
    ("西班牙语", "es"),
    ("葡萄牙语", "pt"),
    ("俄语", "ru"),
    ("粤语", "yue"),
]

# 实时翻译目标语言（界面显示名 → 发给 Hy-MT3 的语言全称）
# 中文提示词中应使用中文语言名（Hy-MT3 模型卡要求，用英文/日文名会降低指令遵循度）
LIVE_TRANSLATE_TARGETS = [
    ("中文", "简体中文"),
    ("英文", "英语"),
    ("日文", "日语"),
]
# 本地翻译默认 / 实时翻译固定使用的翻译模型（按文件名匹配）
TRANSLATE_MODEL_KEY = "hy-mt3-1.8b"
TRANSLATE_MODEL_LABEL = "Hy-MT3-1.8B"
# 实时翻译随每句携带的上文句数（原文/译文各 N 句作为背景信息）
LIVE_TRANSLATE_CONTEXT = 3
# 实时翻译麦克风下拉框的默认项（选中它时沿用 crispasr --live 直接采集系统默认麦克风）
LIVE_MIC_DEFAULT = "默认麦克风（系统默认）"

# 这些后端自身不输出原生时间戳，必须借助 CTC 对齐器(-am)才能生成字幕时间戳
ALIGNER_REQUIRED_BACKENDS = {"qwen3", "qwen3-1.7b", "voxtral", "voxtral4b",
                             "granite", "granite-4.1", "mega-asr"}
# cohere_v2 自带 10ms 词级时间戳，原生输出 SRT 分段，无需对齐器

# 翻译参数默认值（照搬 moss_transcribe/config.json）
DEFAULT_CONFIG = {
    "lang": "auto",
    "device": "auto (自动)",
    "threads": "4",
    "use_vad": False,
    "vad_model": "",
    "vad_thresh": "0.5",
    "use_aligner": True,
    # ---- ASR 防幻觉 / 防标点垃圾参数 ----
    "asr_clean_punct": True,        # 丢弃纯标点/空白字幕，压缩重复标点
    "asr_max_punct_run": 2,         # 连续重复的同一标点最多保留几个
    "asr_vad_min_speech_ms": 250,   # -vspd：短于该长度的语音段直接丢弃
    "asr_vad_min_silence_ms": 150,  # -vsd：静音超过该值才切段
    "asr_vad_speech_pad_ms": 30,    # -vp：语音段前后补的余量
    "asr_vad_max_speech_s": 12,     # -vmsd：语音段超过该秒数强制切开（防长台词）
    "asr_max_segment_len": 30,      # -ml：单条字幕最大字符数（0=不限制）
    "asr_no_fallback": True,        # -nf：解码失败不回退到温度采样（回退会产生乱码）
    "asr_suppress_nst": True,       # -sns：抑制非语音 token（♪、[BLANK_AUDIO] 等）
    "asr_lcs_dedup": "on",          # --lcs-dedup：跨块重复子串去重
    "asr_lcs_min_length": 3,        # --lcs-min-length：只对较长的重复生效
    "asr_split_on_punct": False,    # -sp：按句末标点切分子幕
    "translate_enabled": True,
    "translate_mode": "local",           # local | remote
    "local_translate_model": "",         # 本地翻译模型 GGUF（空 = 自动选用 models 中的 Hy-MT3）
    "local_translate_gpu_layers": -1,    # --chat-gpu-layers：-1 全部放 GPU，0 仅 CPU
    "remote_api_url": "https://api.openai.com/v1",
    "remote_api_key": "",
    "remote_model_name": "gpt-4o-mini",
    "target_lang": "简体中文",
    "context_size": 5,
    "context_use_translated": True,      # 背景里已翻译的句子用译文，保证术语一致
    "translate_batch_size": 3,
    "translate_delay": 0.2,
    "translate_prompt": "",              # 留空 = 使用内置默认提示词
    "translate_source_lang": "",         # 留空 = 跟随识别语言（auto 时不指定）
    # 实时翻译（两段式管线：流式 ASR → 固定 Hy-MT3-1.8B 翻译）
    "live_asr_model": "",
    "live_mic_device": "",               # 实时翻译麦克风设备名（空 = 系统默认麦克风）
    "live_source_lang": "auto",
    "live_target_lang": "中文",
    # 实时翻译专用 VAD 断句参数（与「字幕转写」页的设置相互独立）
    "live_vad_model": "",                # VAD 模型文件名或内置预设名（空 = 自动选 silero）
    "live_vad_thresh": "0.5",
    "live_vad_min_speech_ms": 250,
    "live_vad_min_silence_ms": 150,
    "live_vad_speech_pad_ms": 30,
    "live_vad_max_speech_s": 12.0,
    # 声音克隆 (Qwen3-TTS)
    "clone_backend": "qwen3-tts",
    "clone_model": "",
    "clone_voice_path": "",
    "clone_ref_text": "",
    "clone_output_path": "",
    "clone_target_lang": "",
    "clone_source_lang": "",
    # 外部 crispasr.exe 路径（空 = 使用本目录下的 crispasr.exe）
    "crispasr_exe_path": "",
    # ffmpeg.exe 路径（空 = 自动在 PATH 中查找；PATH 找不到时使用这里手动选择的路径）
    "ffmpeg_path": "",
    # 外部导入的模型文件（绝对路径列表，只登记路径不复制文件）
    "extra_models": [],
    "hf_endpoint": DEFAULT_HF_ENDPOINT,
}

# ---------------------------------------------------------------------------
# 翻译提示词与采样参数
#
# 提示词结构严格遵循腾讯混元 Hy-MT3 官方指令格式（模型卡「Hy-MT3 翻译任务指令
# 示例」：Default Translation + Structured Data 2 带背景信息版本），只保留字幕
# 场景必需的「只输出译文」与「按行对应」两条约束。
# 注意：规则句里不能出现「【待翻译文本】」等正文标记，否则 1.8B 小模型会把规则句
# 当成待翻译正文输出（实测无背景时会整段复读规则的译文）；指令也须精简，冗长的
# 附加规则反而会干扰其遵循度。
#
# 可用占位符：
#   {background_section}  背景信息整块（无上下文时为空串）
#   {background}          背景信息正文
#   {bg_clause}          「请结合背景信息，」等衔接语（无上下文时为空串）
#   {text}               待翻译文本
#   {target_lang}        目标语言
#   {source_clause}      「（源语言：日语）」等说明（未知源语言时为空串）
# ---------------------------------------------------------------------------
DEFAULT_TRANSLATE_PROMPT = (
    "{background_section}"
    "{bg_clause}将以下文本逐行翻译为{target_lang}{source_clause}，"
    "注意只需要输出翻译后的结果，不要额外解释。\n"
    "原文有几行译文就输出几行，逐行对应，不要合并或拆分行。\n"
    "【待翻译文本】\n"
    "{text}"
)

# Hy-MT3 官方推荐的采样参数（模型卡「推理和部署」章节）
TRANSLATE_SAMPLING_LOCAL = {
    "temperature": 0.7,
    "top_p": 0.6,
    "top_k": 20,
    "repetition_penalty": 1.05,
    "max_tokens": 4096,
}

# 远程 OpenAI 兼容接口只接受通用参数（top_k / repetition_penalty 会被拒 400），
# 这里用更低的温度让字幕译文更稳定
TRANSLATE_SAMPLING_REMOTE = {
    "temperature": 0.3,
    "max_tokens": 4096,
}


# ---------------------------------------------------------------------------
# 后端推断 / 模型扫描
# ---------------------------------------------------------------------------
def infer_backend(filename: str) -> str:
    name = filename.lower()
    if "cohere-transcribe-2" in name or "cohere-transcribe2" in name:
        return "cohere_v2"
    if "qwen3-asr-1.7b" in name or "qwen3-1.7b" in name:
        return "qwen3-1.7b"
    if "qwen3-asr" in name or "qwen3-asr-0.6b" in name:
        return "qwen3"
    if "canary" in name:
        return "canary"
    if "parakeet" in name:
        return "parakeet"
    if "haas" in name:
        return "haas"
    if "cohere" in name:
        return "cohere"
    if "granite" in name:
        return "granite"
    if "voxtral4b" in name:
        return "voxtral4b"
    if "voxtral" in name:
        return "voxtral"
    if "mega-asr" in name:
        return "mega-asr"
    return "whisper"


def is_aligner_model(filename: str) -> bool:
    name = filename.lower()
    return ("aligner" in name) or ("forced-aligner" in name)


def is_vad_model(filename: str) -> bool:
    name = filename.lower()
    return ("vad" in name) or ("silero" in name)


def is_tts_model(filename: str) -> bool:
    """TTS/声音克隆相关模型（CosyVoice3 等），不参与 ASR 主模型分类"""
    name = filename.lower()
    return any(k in name for k in (
        "cosyvoice", "s3tok", "campplus", "hift", "-flow", "voices",
        "tada", "kokoro", "piper", "melotts", "fastpitch", "chatterbox",
        "f5-tts", "indextts", "qwen3-tts", "omnivoice", "dots-tts", "moss-tts"))


def is_translate_model(filename: str) -> bool:
    """翻译大模型（Hy-MT 系列），不参与 ASR 主模型分类"""
    return "hy-mt" in filename.lower()


def scan_models():
    """返回 (主模型列表, 对齐器列表)，排除 VAD/TTS/翻译模型"""
    mains, aligners = [], []
    if not os.path.isdir(MODELS_DIR):
        return mains, aligners
    for fn in sorted(os.listdir(MODELS_DIR)):
        if not fn.lower().endswith(".gguf"):
            continue
        if is_vad_model(fn) or is_tts_model(fn) or is_translate_model(fn):
            continue
        if is_aligner_model(fn):
            aligners.append(fn)
        else:
            mains.append(fn)
    return mains, aligners


def scan_clone_models():
    """扫描 models 目录中的声音克隆 talker 模型（Qwen3-TTS talker）"""
    files = []
    if not os.path.isdir(MODELS_DIR):
        return files
    for fn in sorted(os.listdir(MODELS_DIR)):
        low = fn.lower()
        if not low.endswith(".gguf"):
            continue
        # Qwen3-TTS 的 talker：qwen3-tts-*，排除 tokenizer/voice 等伴随文件
        # （tokenizer 会按文件名自动发现，无需在模型下拉中显示）
        if "qwen3-tts" in low and "tokenizer" not in low and "voice" not in low:
            files.append(fn)
    return files


def clone_lang_code(label: str) -> str:
    """声音克隆语言标签 → 语言代码（自动→空串）"""
    for l, code in CLONE_LANGS:
        if l == label:
            return code
    return ""


def scan_vad_models():
    """扫描 models 目录中的 VAD 模型（Silero 为 .bin，其他为 .gguf）"""
    vads = []
    if not os.path.isdir(MODELS_DIR):
        return vads
    for fn in sorted(os.listdir(MODELS_DIR)):
        low = fn.lower()
        if not (low.endswith(".bin") or low.endswith(".gguf")):
            continue
        if is_vad_model(fn):
            vads.append(fn)
    return vads


def classify_model_file(filename: str) -> str:
    """按文件名判断模型用途：vad / tts / aligner / asr"""
    name = filename.lower()
    if is_vad_model(name):
        return "vad"
    if is_tts_model(name):
        return "tts"
    if is_translate_model(name):
        return "translate"
    if is_aligner_model(name):
        return "aligner"
    return "asr"


def is_clone_talker(path: str) -> bool:
    """是否为 Qwen3-TTS talker 模型（tokenizer/voice 等伴随文件不算）"""
    low = os.path.basename(path).lower()
    return "qwen3-tts" in low and "tokenizer" not in low and "voice" not in low


def collect_model_lists(extra_paths=None):
    """扫描 models 目录并合并外部导入的模型，按用途分组。
    返回 {"asr": [(显示名, 绝对路径), ...], "aligner": [...], "vad": [...], "clone": [...]}；
    外部模型与 models 目录内的文件同名时，显示名改用完整路径以示区分。"""
    entries = []
    if os.path.isdir(MODELS_DIR):
        for fn in sorted(os.listdir(MODELS_DIR)):
            p = os.path.join(MODELS_DIR, fn)
            if os.path.isfile(p) and fn.lower().endswith(MODEL_EXTS):
                entries.append((fn, os.path.abspath(p)))
    names = {d.lower() for d, _ in entries}
    for p in extra_paths or []:
        p = os.path.abspath(p)
        if not os.path.isfile(p) or any(os.path.normcase(p) == os.path.normcase(q)
                                         for _, q in entries):
            continue
        base = os.path.basename(p)
        disp = p if base.lower() in names else base
        names.add(disp.lower())
        entries.append((disp, p))

    groups = {"asr": [], "aligner": [], "vad": [], "clone": []}
    for disp, p in entries:
        cat = classify_model_file(os.path.basename(p))
        if cat == "vad":
            groups["vad"].append((disp, p))
        elif cat == "aligner":
            groups["aligner"].append((disp, p))
        elif cat == "tts":
            if is_clone_talker(p):
                groups["clone"].append((disp, p))
            # tokenizer / voice 等伴随文件由 crispasr 自动发现，不进下拉框
        elif cat == "translate":
            continue                 # 翻译模型不进入 ASR 下拉框
        else:
            groups["asr"].append((disp, p))
    return groups


def find_translate_model(extra_paths=None) -> str:
    """查找 Hy-MT3-1.8B 翻译模型（实时翻译固定模型 / 本地翻译默认模型；models 目录优先，其次外部导入）"""
    def _match(fn):
        return fn.lower().endswith(".gguf") and TRANSLATE_MODEL_KEY in fn.lower()

    if os.path.isdir(MODELS_DIR):
        for fn in sorted(os.listdir(MODELS_DIR)):
            if _match(fn):
                p = os.path.join(MODELS_DIR, fn)
                if os.path.isfile(p):
                    return os.path.abspath(p)
    for p in extra_paths or []:
        if _match(os.path.basename(p)) and os.path.isfile(p):
            return os.path.abspath(p)
    return ""


def find_free_port() -> int:
    """向系统申请一个空闲的本地 TCP 端口（本地 crispasr 翻译服务使用）"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_ffmpeg(manual_path: str = "") -> str:
    """查找 ffmpeg：优先自动在 PATH 中查找；PATH 找不到时用手动指定的路径；都没有返回空串"""
    found = shutil.which("ffmpeg")
    if found:
        return found
    p = (manual_path or "").strip()
    if p:
        p = os.path.normpath(p if os.path.isabs(p) else os.path.join(APP_DIR, p))
        if os.path.isfile(p):
            return p
    return ""


def resolve_ffprobe(ffmpeg_path: str = "") -> str:
    """查找 ffprobe：优先在 PATH 中查找；PATH 找不到时尝试 ffmpeg 同目录"""
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg = resolve_ffmpeg(ffmpeg_path)
    if ffmpeg:
        for name in ("ffprobe.exe", "ffprobe"):
            cand = os.path.join(os.path.dirname(ffmpeg), name)
            if os.path.isfile(cand):
                return cand
    return ""


def list_microphones(ffmpeg_path: str = "") -> list[str]:
    """枚举本机音频输入设备名（Windows 下用 ffmpeg dshow；找不到 ffmpeg 时返回空列表）"""
    ffmpeg = resolve_ffmpeg(ffmpeg_path)
    if not ffmpeg:
        return []
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=20)
        out = proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        return []
    devices = []
    # 输出形如：[in#0 @ ...] "麦克风 (WO Mic Device)" (audio)
    for line in out.splitlines():
        m = re.search(r'\]\s+"([^"]+)"\s+\(audio\)', line)
        if m and m.group(1) not in devices:
            devices.append(m.group(1))
    return devices


def _var_int(var, default: int = 0) -> int:
    """安全读取 Tk IntVar（输入框为空/非法时回落默认值）"""
    try:
        return int(var.get() or 0)
    except Exception:
        return default


def _var_float(var, default: float = 0.0) -> float:
    """安全读取 Tk DoubleVar（输入框为空/非法时回落默认值）"""
    try:
        return float(var.get() or 0)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# 模型在线下载
#
# 可下载的模型目录（ASR / TTS / VAD / 分词器 / 对齐器 / 翻译模型），全部来自 Hugging Face
# 上的公开 GGUF 仓库。下载地址：{endpoint}/{repo}/resolve/main/{file}
# ---------------------------------------------------------------------------
def _cat(cat, label, repo, file, mb, note=""):
    return {"kind": "cat", "cat": cat, "label": label, "repo": repo,
            "file": file, "mb": mb, "note": note}


MODEL_CATALOG = [
    # ---- ASR 主模型 ----
    _cat("asr", "Qwen3-ASR 0.6B (q4_k)", "cstr/qwen3-asr-0.6b-GGUF",
         "qwen3-asr-0.6b-q4_k.gguf", 669, "中/日/英等多语言，推荐首选；时间戳需搭配对齐器"),
    _cat("asr", "Qwen3-ASR 0.6B (q8_0)", "cstr/qwen3-asr-0.6b-GGUF",
         "qwen3-asr-0.6b-q8_0.gguf", 1007, "精度更高，速度稍慢"),
    _cat("asr", "Qwen3-ASR 1.7B (q4_k)", "cstr/qwen3-asr-1.7b-GGUF",
         "qwen3-asr-1.7b-q4_k.gguf", 1607, "更大更准，多语言；时间戳需搭配对齐器"),
    _cat("asr", "Qwen3-ASR 1.7B (q8_0)", "cstr/qwen3-asr-1.7b-GGUF",
         "qwen3-asr-1.7b-q8_0.gguf", 2507, "精度更高，速度较慢"),
    _cat("asr", "Parakeet TDT 0.6B v3 (q4_k)", "cstr/parakeet-tdt-0.6b-v3-GGUF",
         "parakeet-tdt-0.6b-v3-q4_k.gguf", 418, "轻量快速，自带词级时间戳"),
    _cat("asr", "Haas-ja v1.0 (q8_0)", "cstr/Haas-ja-v1.0-GGUF",
         "haas-ja-v1.0-q8_0.gguf", 626, "日语专用，速度快，推荐；自带词级时间戳，无需对齐器"),
    _cat("asr", "Haas-ja v1.0 (q4_k)", "cstr/Haas-ja-v1.0-GGUF",
         "haas-ja-v1.0-q4_k.gguf", 368, "更轻量；日语专用，自带词级时间戳，无需对齐器"),
    _cat("asr", "Haas-ja v1.0 (f16)", "cstr/Haas-ja-v1.0-GGUF",
         "haas-ja-v1.0-f16.gguf", 1176, "全精度权重；日语专用，自带词级时间戳，无需对齐器"),
    _cat("asr", "Canary 1B v2 (q5_0)", "cstr/canary-1b-v2-GGUF",
         "canary-1b-v2-q5_0.gguf", 720, "欧洲多语言，自带时间戳"),
    _cat("asr", "Canary 1B v2 (q8_0)", "cstr/canary-1b-v2-GGUF",
         "canary-1b-v2-q8_0.gguf", 1049, "精度更高"),
    _cat("asr", "Voxtral Mini 3B (q4_k)", "cstr/voxtral-mini-3b-2507-GGUF",
         "voxtral-mini-3b-2507-q4_k.gguf", 2653, "需搭配对齐器生成时间戳"),
    _cat("asr", "Voxtral Mini 4B Realtime (q4_k)", "cstr/voxtral-mini-4b-realtime-GGUF",
         "voxtral-mini-4b-realtime-q4_k.gguf", 2524, "实时版，需搭配对齐器生成时间戳"),
    _cat("asr", "Cohere Transcribe 2 (q4_k)", "cstr/cohere-transcribe-2.0-GGUF",
         "cohere-transcribe-2-q4_k.gguf", 1252, "自带词级时间戳，无需对齐器"),
    _cat("asr", "Cohere Transcribe 2 (q8_0)", "cstr/cohere-transcribe-2.0-GGUF",
         "cohere-transcribe-2-q8_0.gguf", 2314, "精度更高，自带词级时间戳"),
    _cat("asr", "Cohere Transcribe 2 Nano (q4_k)", "cstr/cohere-transcribe-2.0-nano-GGUF",
         "cohere-transcribe-2-nano-q4_k.gguf", 284, "轻量快速，自带词级时间戳"),
    _cat("asr", "Cohere Transcribe 03-2026 (q5_0)", "cstr/cohere-transcribe-03-2026-GGUF",
         "cohere-transcribe-q5_0.gguf", 1739, "旧版 cohere 后端"),
    _cat("asr", "Granite Speech 4.0 1B (q4_k)", "cstr/granite-speech-4.0-1b-GGUF",
         "granite-speech-4.0-1b-q4_k.gguf", 2941, "需搭配对齐器生成时间戳"),
    _cat("asr", "Whisper tiny", "ggerganov/whisper.cpp", "ggml-tiny.bin", 78, "英语为主，最轻量"),
    _cat("asr", "Whisper base", "ggerganov/whisper.cpp", "ggml-base.bin", 148, "多语言，轻量"),
    _cat("asr", "Whisper small", "ggerganov/whisper.cpp", "ggml-small.bin", 488, "多语言"),
    _cat("asr", "Whisper medium", "ggerganov/whisper.cpp", "ggml-medium.bin", 1534, "多语言，更准"),
    _cat("asr", "Whisper large-v3-turbo", "ggerganov/whisper.cpp",
         "ggml-large-v3-turbo.bin", 1625, "多语言，推荐"),
    _cat("asr", "Whisper large-v3", "ggerganov/whisper.cpp", "ggml-large-v3.bin", 3095, "多语言，最准"),
    # ---- 对齐器（为无原生时间戳的后端生成字幕时间戳） ----
    _cat("aligner", "Canary CTC Aligner (q4_k)", "cstr/canary-ctc-aligner-GGUF",
         "canary-ctc-aligner-q4_k.gguf", 392, "25+ 语言通用对齐器，推荐"),
    _cat("aligner", "Canary CTC Aligner (q8_0)", "cstr/canary-ctc-aligner-GGUF",
         "canary-ctc-aligner-q8_0.gguf", 667, "精度更高"),
    _cat("aligner", "Qwen3 Forced Aligner 0.6B (q4_k)", "cstr/qwen3-forced-aligner-0.6b-GGUF",
         "qwen3-forced-aligner-0.6b-q4_k.gguf", 529, "多语言，建议同时开启 VAD"),
    _cat("aligner", "Qwen3 Forced Aligner 0.6B (q8_0)", "cstr/qwen3-forced-aligner-0.6b-GGUF",
         "qwen3-forced-aligner-0.6b-q8_0.gguf", 986, "精度更高"),
    # ---- VAD ----
    _cat("vad", "Silero VAD v5.1.2 (ggml-silero)", "ggml-org/silero-v5.1.2",
         "ggml-silero-v5.1.2.bin", 1, "最常用的语音活动检测模型"),
    _cat("vad", "FireRed VAD", "cstr/firered-vad-GGUF", "firered-vad.gguf", 2, "轻量 VAD"),
    _cat("vad", "MarbleNet VAD", "cstr/marblenet-vad-GGUF", "marblenet-vad.gguf", 0.4, "轻量 VAD"),
    _cat("vad", "Whisper VAD (q4_k)", "cstr/whisper-vad-encdec-asmr-GGUF",
         "whisper-vad-asmr-q4_k.gguf", 25, "实验性"),
    # ---- TTS / 声音克隆 ----
    _cat("tts", "Qwen3-TTS 0.6B Base 12Hz (q8_0)", "cstr/qwen3-tts-0.6b-base-GGUF",
         "qwen3-tts-12hz-0.6b-base-q8_0.gguf", 986, "声音克隆 talker，推荐；需搭配 12Hz tokenizer"),
    _cat("tts", "Qwen3-TTS 0.6B Base 12Hz (q4_k)", "cstr/qwen3-tts-0.6b-base-GGUF",
         "qwen3-tts-12hz-0.6b-base-q4_k.gguf", 533, "体积更小的 talker；需搭配 12Hz tokenizer"),
    # ---- TTS tokenizer（Qwen3-TTS 伴随模型） ----
    _cat("tokenizer", "Qwen3-TTS Tokenizer 12Hz (q8_0)", "cstr/qwen3-tts-tokenizer-12hz-GGUF",
         "qwen3-tts-tokenizer-12hz-q8_0.gguf", 291, "Qwen3-TTS 必需的伴随模型"),
    _cat("tokenizer", "Qwen3-TTS Tokenizer 12Hz (f16)", "cstr/qwen3-tts-tokenizer-12hz-GGUF",
         "qwen3-tts-tokenizer-12hz.gguf", 359, "Qwen3-TTS 必需的伴随模型"),
    # ---- 翻译模型（本地翻译 / 实时翻译，crispasr --server --chat-model） ----
    _cat("translate", "Hy-MT3 1.8B (Q4_K_M)", "tencent/Hy-MT3-1.8B-GGUF",
         "Hy-MT3-1.8B-Q4_K_M.gguf", 1286, "本地 / 实时翻译默认模型，体积适中，推荐"),
    _cat("translate", "Hy-MT3 1.8B (Q8_0)", "tencent/Hy-MT3-1.8B-GGUF",
         "Hy-MT3-1.8B-Q8_0.gguf", 1820, "精度更高，体积更大"),
]


def catalog_url(item: dict, endpoint: str) -> str:
    """下载目录条目 → 直链（endpoint 为镜像站点时自动改走镜像）"""
    if item.get("url"):
        return item["url"]
    return f"{(endpoint or DEFAULT_HF_ENDPOINT).rstrip('/')}/{item['repo']}/resolve/main/{item['file']}"


def fmt_size(mb) -> str:
    """MB 数 → 便于阅读的大小"""
    try:
        mb = float(mb)
    except (TypeError, ValueError):
        return ""
    if mb <= 0:
        return ""
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    if mb < 10:
        return f"{mb:.1f} MB"
    return f"{mb:.0f} MB"


class DownloadCancelled(Exception):
    """用户取消下载（.part 文件保留，下次可续传）"""


# Python 3.10 的 urllib 不识别 308 重定向（hf-mirror.com 会返回），按 302 处理
class _RedirectHandler(urllib.request.HTTPRedirectHandler):
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code == 308:
            code = 302
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_file(url: str, dest: str, on_progress=None, check_stop=None,
                  retries: int = 3, log=None):
    """HTTP 下载到 dest（纯标准库，支持断点续传）。
    未下完的数据写在 dest.part 中，中断后再次下载从断点继续；
 on_progress(done, total, speed) 的 done/total 为字节数（total 未知为 None），speed 为字节/秒。"""
    if os.path.isfile(dest):
        return                                   # 已存在，视为下载完成
    part = dest + ".part"
    opener = urllib.request.build_opener(_RedirectHandler)
    last_err = None
    for attempt in range(1, retries + 1):
        if check_stop and check_stop():
            raise DownloadCancelled()
        try:
            done = os.path.getsize(part) if os.path.isfile(part) else 0
            headers = {"User-Agent": "crispasr-gui/1.0"}
            if done > 0:
                headers["Range"] = f"bytes={done}-"
            try:
                resp = opener.open(urllib.request.Request(url, headers=headers), timeout=60)
            except urllib.error.HTTPError as e:
                if done and e.code == 416:      # .part 已是完整文件
                    os.replace(part, dest)
                    return
                raise
            with resp:
                status = getattr(resp, "status", 200)
                if done and status == 200:
                    done = 0                    # 服务器不支持续传，从头下载
                length = resp.headers.get("Content-Length")
                total = done + int(length) if length else None
                speed_bytes, speed_t, last_cb = 0, time.time(), 0.0
                with open(part, "ab" if done else "wb") as f:
                    while True:
                        if check_stop and check_stop():
                            raise DownloadCancelled()
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        speed_bytes += len(chunk)
                        if on_progress and time.time() - last_cb >= 0.3:
                            now = time.time()
                            on_progress(done, total, speed_bytes / max(now - speed_t, 1e-6))
                            speed_bytes, speed_t, last_cb = 0, now, now
                if total is not None and done < total:
                    raise IOError(f"下载不完整（{done}/{total} 字节）")
            os.replace(part, dest)
            if on_progress:
                on_progress(done, total or done, 0)
            return
        except DownloadCancelled:
            raise
        except Exception as e:
            last_err = e
            if log:
                log(f"下载出错（第 {attempt}/{retries} 次）: {e}")
            # 4xx（链接不存在/无权限）重试没有意义，直接失败；其余情况稍后重试
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500:
                break
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"下载失败: {last_err}")


# ---------------------------------------------------------------------------
# 大模型翻译（OpenAI 兼容 API，纯标准库实现，无第三方依赖）
# 本地引擎由 crispasr 自身提供：crispasr --server --chat-model <GGUF>
# 在本地起一个 OpenAI 兼容服务（POST /v1/chat/completions）
# ---------------------------------------------------------------------------
def _auth_headers(api_key: str) -> dict:
    """远程 API 鉴权头；api_key 为空或本地占位值时不发送 Authorization"""
    key = (api_key or "").strip()
    if not key or key == "not-needed":
        return {}
    return {"Authorization": f"Bearer {key}"}


def check_server_running(base_url: str, api_key: str = "") -> bool:
    try:
        req = urllib.request.Request(f"{base_url}/models",
                                     headers=_auth_headers(api_key))
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _http_ok(url: str, timeout: float = 2.0) -> bool:
    """GET 请求是否返回 200（用于探测 crispasr 服务 /health 就绪状态）"""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_crispasr_chat_server(exe_path: str, model_path: str, port: int,
                               gpu_layers: int = -1, ctx: int = 8192,
                               on_log=None) -> subprocess.Popen:
    """启动本地 crispasr HTTP 服务承载翻译模型（--server --chat-model）。

    服务提供 OpenAI 兼容的 POST /v1/chat/completions；GET /health 返回 200 且
    最小 chat 请求成功后才视为就绪（chat 模型加载失败时 /health 仍为 200，
    仅 chat 接口返回 500）。ctx 默认 8192（Hy-MT3 模型卡 max_context），
    留足上下文背景 + 输出 token 的空间。"""
    cmd = [
        exe_path,
        "--server",
        "--chat-model", model_path,
        "--port", str(port),
        "--host", "127.0.0.1",
        "--chat-gpu-layers", str(gpu_layers),
        "--chat-ctx", str(ctx),
    ]
    if on_log:
        on_log(f"启动 crispasr 翻译服务: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)

    # 守护线程持续消费输出，防止管道缓冲区满导致死锁；仅转发启动阶段日志
    def _drain_output(p, logger):
        start_time = time.time()
        try:
            for line in iter(p.stdout.readline, b''):
                line = line.decode('utf-8', errors='replace').rstrip()
                if not line:
                    continue
                if time.time() - start_time < 15:
                    if logger:
                        logger(f"[crispasr-server] {line}")
        except Exception:
            pass

    threading.Thread(target=_drain_output, args=(proc, on_log), daemon=True).start()

    health_url = f"http://127.0.0.1:{port}/health"
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    probe_payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "temperature": 0.0,
    }
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"crispasr 翻译服务启动失败，退出码: {proc.returncode}")
        if _http_ok(health_url):
            # crispasr 即使 --chat-model 加载失败也会正常启动 HTTP 服务（/health 仍为 200，
            # 仅在调用 chat 接口时返回 500），因此就绪后再发一个最小 chat 请求确认模型可用
            try:
                _http_post_json(chat_url, probe_payload, timeout=60.0)
                if on_log:
                    on_log(f"crispasr 翻译服务已就绪 (端口 {port})")
                return proc
            except urllib.error.HTTPError as e:
                if e.code != 503:  # 503 = 仍在校验/加载，继续等待
                    detail = ""
                    try:
                        detail = e.read().decode("utf-8", errors="replace").strip()[:200]
                    except Exception:
                        pass
                    stop_translate_server(proc, on_log)
                    raise RuntimeError(f"crispasr 翻译模型加载失败（HTTP {e.code}）: {model_path}"
                                       + (f"\n{detail}" if detail else ""))
            except Exception:
                pass  # 连接异常等瞬时错误，下一轮重试
        time.sleep(0.3)
    stop_translate_server(proc)
    raise TimeoutError("crispasr 翻译服务启动超时（180秒）")


def stop_translate_server(proc: subprocess.Popen, on_log=None):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
        if on_log:
            on_log("crispasr 翻译服务已停止")
    except Exception as e:
        if on_log:
            on_log(f"停止 crispasr 翻译服务时出错: {e}")


def _http_post_json(url: str, payload: dict, timeout: float = 300.0,
                    headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _safe_format(template: str, **kwargs) -> str:
    """模板占位符缺失/非法时不抛异常，未知占位符原样保留。"""
    class _Default(dict):
        def __missing__(self, key):
            return "{" + key + "}"

    try:
        return template.format_map(_Default(kwargs))
    except (ValueError, IndexError):
        out = template
        for k, v in kwargs.items():
            out = out.replace("{" + k + "}", str(v))
        return out


# 模型偶尔给译文加上的外层杂质：常见前缀 / 代码围栏 / 整段包裹引号
_TRANSLATE_PREFIX_RE = re.compile(
    r'^(?:[*_]{1,2}\s*)?'
    r'(?:'
    r'(?:译文|翻译结果|翻译如下|翻译|输出|Translation|Translated(?:\s+text)?)'
    r'\s*(?:[*_]{1,2})?\s*[:：]\s*(?:[*_]{1,2})?\s*'
    r'|(?:【译文】|\[译文\]|【翻译】|\[翻译\]|【翻译结果】|\[翻译结果\])'
    r'\s*(?:[*_]{1,2})?\s*(?:[:：]\s*)?'
    r')',
    re.I)
_QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"),
                ("「", "」"), ("『", "』"))


def clean_translation_output(content: str, source_text: str = "") -> str:
    """清洗模型输出的外层杂质，降低「译文：xxx」、外层引号或 ``` 围栏被写进字幕的概率。

    只剥离整段被同一对引号完整包裹、且原文没有同类引号的情况，不改动正文与换行。
    """
    out = (content or "").strip()
    if not out:
        return out
    # 1) 整段被 ``` 代码围栏包裹（``` 或 ```text）
    if out.startswith("```") and out.endswith("```") \
            and out.count("```") == 2 and len(out) > 6:
        out = out[3:-3].strip()
        first_nl = out.find("\n")
        if first_nl != -1 and re.fullmatch(r'[A-Za-z0-9_+.-]*', out[:first_nl].strip()):
            out = out[first_nl + 1:].strip()
    # 2) 外层包裹引号 / 常见前缀（最多两轮，处理「“译文：xxx”」这类叠加）
    src = (source_text or "").strip()
    src_quoted = any(src.startswith(a) and src.endswith(b) for a, b in _QUOTE_PAIRS)
    for _ in range(2):
        before = out
        for lq, rq in _QUOTE_PAIRS:
            if len(out) > len(lq) + len(rq) and out.startswith(lq) and out.endswith(rq):
                inner = out[len(lq):-len(rq)]
                # 内部还有同类引号说明不是整段包裹（如 “你好”和“再见”），不剥
                if lq not in inner and rq not in inner and not src_quoted:
                    out = inner.strip()
                break
        out = _TRANSLATE_PREFIX_RE.sub("", out, count=1).strip()
        if out == before:
            break
    return out


def build_translate_prompt(text: str, background: str, target_lang: str,
                           source_lang: str = "", template: str = "") -> str:
    """组装翻译提示词。

    template 为空时使用内置默认模板（DEFAULT_TRANSLATE_PROMPT）；
    有上下文时自动插入「背景信息」块（调用方按 [上文·译文]/[下文·原文] 分区），
    无上下文时整块省略。
    """
    tpl = (template or "").strip() or DEFAULT_TRANSLATE_PROMPT
    has_bg = bool((background or "").strip())
    bg_clause = "请结合背景信息，" if has_bg else ""
    source_clause = f"（源语言：{source_lang}）" if source_lang else ""
    background_section = f"【背景信息】\n{background}\n\n" if has_bg else ""
    return _safe_format(
        tpl,
        background_section=background_section,
        background=background or "",
        bg_clause=bg_clause,
        text=text,
        target_lang=target_lang,
        source_clause=source_clause,
    )


def build_minimal_translate_prompt(text: str, target_lang: str, source_lang: str = "") -> str:
    """最简翻译提示词（Hy-MT3 官方默认格式），仅在主提示词触发「提示词复读」时兜底重试"""
    source_clause = f"（源语言：{source_lang}）" if source_lang else ""
    return (f"将以下文本翻译为{target_lang}{source_clause}，"
            f"注意只需要输出翻译后的结果，不要额外解释：\n\n{text}")


# 提示词复读检测：模型把提示词里的规则句当成待翻译文本时，译文会同时命中多条规则特征
# （如「不要合并或拆分」+「字幕表达习惯」）。原文本身含这些词时不判定，避免误伤。
_TRANSLATE_LEAK_HINTS = (
    ("待翻译文本", "待翻譯文本"),
    ("不要额外解释", "不要额外解釋", "只需要输出翻译", "only output the translated result"),
    ("不要合并或拆分", "不要合併或拆分", "without merging or splitting", "do not merge or split"),
    ("逐行对应", "逐行對應", "原文有几行", "line by line"),
    ("字幕表达习惯", "字幕表達習慣", "subtitle expression", "subtitle conventions"),
    ("背景信息保持一致", "background information remain"),
)


def is_prompt_leak_output(output: str, source_text: str = "") -> bool:
    """译文是否疑似复读了提示词规则句而非翻译原文（至少命中两组规则特征）"""
    out = (output or "").lower()
    src = (source_text or "").lower()
    hits = 0
    for group in _TRANSLATE_LEAK_HINTS:
        if any(h in out for h in group) and not any(h in src for h in group):
            hits += 1
    return hits >= 2


def translate_text(text: str, base_url: str, model: str, api_key: str = "not-needed",
                   background_text: str = "", target_lang: str = "简体中文",
                   max_retries: int = 3, prompt_template: str = "",
                   source_lang: str = "", sampling: dict = None,
                   on_log=None) -> str:
    """调用 OpenAI 兼容 /v1/chat/completions 翻译单段文本

    api_key 非空且非 "not-needed" 时以 Authorization: Bearer 发送；
    重试耗尽仍失败抛 RuntimeError；模型连续返回空内容或复读提示词时告警并退回原文。"""
    user_message = build_translate_prompt(text, background_text, target_lang,
                                          source_lang, prompt_template)
    fallback_message = build_minimal_translate_prompt(text, target_lang, source_lang)
    params = dict(sampling if sampling is not None else TRANSLATE_SAMPLING_LOCAL)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_message}],
        "stream": False,
    }
    payload.update(params)

    headers = _auth_headers(api_key)
    last_err = None        # None = 最后一次尝试是「返回空内容/复读提示词」而非请求异常
    leaked = False
    for attempt in range(1, max_retries + 1):
        try:
            resp = _http_post_json(f"{base_url}/chat/completions", payload,
                                   timeout=300.0, headers=headers)
            choice = resp["choices"][0]
            content = (choice.get("message") or {}).get("content") or ""
            content = clean_translation_output(content, text)
            if content and not is_prompt_leak_output(content, text):
                return content
            last_err = None
            if content:
                # 模型把提示词规则句当成待翻译文本：改用最小提示词重试
                leaked = True
                payload["messages"] = [{"role": "user", "content": fallback_message}]
                if on_log:
                    on_log(f"⚠ 模型输出疑似复读提示词，改用最小提示词重试: {text}")
            else:
                leaked = False
        except Exception as e:
            last_err = e
        if attempt < max_retries:
            time.sleep(2 ** attempt)

    if last_err is None:
        if on_log:
            if leaked:
                on_log(f"⚠ 模型仍复读提示词，保留原文: {text}")
            else:
                on_log(f"⚠ 模型返回空内容，保留原文: {text}")
        return text
    raise RuntimeError(f"翻译出错（重试 {max_retries} 次后仍失败）: {last_err}")


# ---------------------------------------------------------------------------
# 字幕标点垃圾清理
#
# ASR（尤其是 qwen3 这类自回归 LLM 后端）在静音/噪声段上容易「幻觉」出
# 一长串标点（如「。。。。。。」）。实测日语影片转写还有以下失效模式：
#   A) 交错标点洪水：「…。…。…。」连打数百次（单字符连打规则压不住）
#   B) 负毫秒时间码：「00:00:00,-10」（部分播放器直接跳过该条字幕）
#   C) 喘息词堆叠：「はぁはぁ…はぁはぁ…やぁ、やぁ…」占满整条字幕
#   D) 同句重复输出：「イッた…イッたんだろ…イッた…イッた」
#   E) 句首标点：「。会議長かったね」「、ちょっといいかな?」
#   F) 时间轴重叠：修正 B 后若仍与相邻块重叠需强制排序
#
# 处理流程（clean_punct_garbage）：
#   1) 整条字幕没有任何可读字符（字母/数字/汉字/假名/韩文）→ 直接丢弃
#   2) 连续重复的同一标点 → 压缩到最多 N 个（「。。。」→「。。」）
#   3) 交错标点洪水（…。…。…）→ 压成一个省略号
#   4) 喘息词去重（同行只保留首次，密集行只保留少量做氛围）
#   5) 实义片段去重（ASR 把同一句话反复输出时只保留首个）
#   6) 清理句首/句尾悬挂标点
# 时间码修复（fix_negative_timestamps / fix_timeline_overlaps）在 parse 之后调用。
# ---------------------------------------------------------------------------

# 连续重复的同一标点/符号（\w 含中日韩文字与字母数字，不会被误伤）
_PUNCT_RUN_RE = re.compile(r'([^\w\s])\1+', re.UNICODE)
# 至少一个「可读字符」：\w 去下划线 = 字母 + 数字 + 汉字 + 假名 + 韩文
_READABLE_RE = re.compile(r'[^\W_]', re.UNICODE)
# SRT 时间码行（允许负毫秒，ASR 偶尔输出 00:00:00,-10）
_SRT_TS_RE = re.compile(
    r'^(\d{2}):(\d{2}):(\d{2}),(-?\d+) --> (\d{2}):(\d{2}):(\d{2}),(-?\d+)$')
# 交错标点洪水：省略号与顿号/句号交替连打（…。…。…、…、）或句点连打
_PUNCT_FLOOD_RE = re.compile(r'(?:[…‥][、。]?){3,}|\.{4,}')
# 日语标点分隔（用于把字幕切成片段做去重）
_JP_SEP_RE = re.compile(r'([、。！？!?…‥]+)')
# 无实义的喘息/拟声词（1-3 假名），重复堆叠时压缩
_MOAN_WORDS = frozenset((
    'あ あー あぁ ああ あっ あう あぁっ ああっ ああぁ ああぁぁ あぁぁ あん あぁん あーっ '
    'うっ うぅ うう うぅっ うーん えっ えぇ ええ おっ おぉ おお '
    'くっ くぅ ぐっ ぐぅ ごっ ごくり じゅぷ じゅる じゅるっ '
    'ちゅ ちゅっ ちゅぅ ちゅー ちゅう ちゅぅぅ ちゅぷ ちゅうっ '
    'づっ づぷ ずっ ずぷ ずる '
    'はっ はぁ はあ はぁっ はあっ はーっ ぱっ ぱん ぱぁ ぱんっ '
    'ひっ ひぃ ふっ ふぅ ふふ ふふっ へっ ほっ '
    'むっ むぅ むぐっ やっ やぁ やあ やぁっ よっ '
    'ん んっ んぉ んぅ んぁ んん んー んぐ んぐっ んちゅ んふ んふっ んあ んーっ'
).split())
# 即使重复也有实义、不参与喘息压缩的短词
_MOAN_KEEP = frozenset(
    'だめ ダメ やだ やめ まだ そう そこ ここ これ それ なに なん はい いい '
    'いく イク いくっ イクっ うん えっ ちょっと'.split())
# 喘息词：1-3 假名且以小写假名/促音/长音结尾（ゃゅょっぁぃぅぇぉー）
_MOAN_SHAPE_RE = re.compile(r'^[ぁ-んーゃゅょっぁぃぅぇぉ]{1,3}$')
_MOAN_TAIL_RE = re.compile(r'[っぁぃぅぇぉゃゅょー]$')


def has_readable_text(text: str) -> bool:
    """文本是否含有可读内容（字母/数字/汉字/假名/韩文等）"""
    return bool(_READABLE_RE.search(text or ""))


def _is_moan_token(token: str) -> bool:
    """token 是否为无实义的喘息/拟声词"""
    if token in _MOAN_KEEP:
        return False
    if token in _MOAN_WORDS:
        return True
    return (len(token) <= 3 and _MOAN_SHAPE_RE.match(token) is not None
            and _MOAN_TAIL_RE.search(token) is not None)


def collapse_punct_runs(text: str, max_run: int = 2) -> str:
    """把连续重复的同一标点压缩到最多 max_run 个"""
    if not text or max_run < 1:
        return text

    def _rep(m):
        return m.group(0) if len(m.group(0)) <= max_run else m.group(1) * max_run

    return _PUNCT_RUN_RE.sub(_rep, text)


def _dedup_fragments(frags):
    """去掉重复出现的片段（ASR 把同一句话在一条字幕里反复输出）"""
    dedup = []
    seen = set()
    for f in frags:
        if f in seen:
            continue
        seen.add(f)
        dedup.append(f)
    return dedup


def _collapse_moans_by_token(text: str):
    """按标点分词，压缩喘息词：相邻重复→1 次，同行重复→只保留首次"""
    parts = _JP_SEP_RE.split(text)
    out = []
    seen_moan = set()
    prev_moan = None
    for i, p in enumerate(parts):
        if i % 2 == 1:               # 分隔符
            out.append(p)
            continue
        if not p:
            continue
        if _is_moan_token(p):
            if p == prev_moan or p in seen_moan:
                continue             # 丢弃重复喘息
            seen_moan.add(p)
            prev_moan = p
        else:
            prev_moan = None
        out.append(p)
    return ''.join(out)


def _deep_clean_text(text: str) -> str:
    """日语字幕深度清理：交错标点洪水 + 喘息词堆叠 + 同句重复 + 悬挂标点"""
    t = text
    # 1) 交错标点洪水（…。…。…。/…、…、…）压成一个省略号
    t = _PUNCT_FLOOD_RE.sub('…', t)
    # 2) 单字符重复标点归并
    t = re.sub(r'([。、！？!?，,~〜])\1+', r'\1', t)
    t = re.sub(r'…[、。]+', '…', t)
    t = re.sub(r'[、。]{2,}', '。', t)
    t = re.sub(r'…{2,}', '…', t)
    t = re.sub(r'！+', '！', t)
    t = re.sub(r'\?{2,}', '?', t)
    t = re.sub(r'！\?|\?!', '!?', t)
    # 3) 喘息词级压缩（迭代两轮：第一轮去重会暴露新的相邻重复）
    for _ in range(2):
        nt = _collapse_moans_by_token(t)
        if nt == t:
            break
        t = nt
    # 4) 密集省略号行（≥4 个…）：ASR 输出失控，只保留实义片段（去重后最多 2 个）
    #    外加至多 1 个喘息片段做氛围
    if t.count('…') >= 4:
        frags = [x.strip() for x in re.split(r'[…‥]+', t) if x.strip()]
        content = [f for f in frags if not _is_moan_token(f)]
        moans = [f for f in frags if _is_moan_token(f)]
        kept = _dedup_fragments(content)[:2] + moans[:1]
        t = '…'.join(kept) if kept else ''
    else:
        # 5) 中度密集（2-3 个…）：丢弃喘息片段、实义片段去重后拼接
        frags = [x.strip() for x in re.split(r'[…‥]+', t) if x.strip()]
        content = [f for f in frags if not _is_moan_token(f)]
        if len(content) >= 2 and len(content) < len(frags) + 1:
            t = '、'.join(_dedup_fragments(content)[:4])
    # 6) 悬挂标点与首尾清理
    t = re.sub(r'\s+([、。！？!?…])', r'\1', t)
    t = re.sub(r'([、。！？!?…])\s+', r'\1', t)
    t = re.sub(r'^[、。！？!?…\s]+', '', t)
    t = re.sub(r'[、。…]+$', '', t)
    t = re.sub(r'…[、。]+', '…', t)
    t = re.sub(r'[、。]{2,}', '。', t)
    t = re.sub(r'…{2,}', '…', t)
    return t.strip()


def clean_punct_garbage(subtitles, max_run: int = 2):
    """清理字幕里的标点垃圾，返回 (清理后的列表, 丢弃条数)"""
    cleaned = []
    dropped = 0
    for sub in subtitles:
        text = sub.get("text", "")
        new_text = collapse_punct_runs(text, max_run)
        # 日语场景深度清理：仅当含假名（日语字幕）或出现标点洪水时启用，
        # 纯中文/英文字幕不受影响（中文句尾句号等正常标点会被保留）
        if re.search(r'[ぁ-んァ-ヶ]', new_text) or _PUNCT_FLOOD_RE.search(new_text):
            new_text = _deep_clean_text(new_text)
        new_text = new_text.strip()
        if not has_readable_text(new_text):
            dropped += 1
            continue
        new_sub = dict(sub)
        new_sub["text"] = new_text
        new_sub["id"] = str(len(cleaned) + 1)      # 删除后重新编号，避免序号断档
        cleaned.append(new_sub)
    return cleaned, dropped


def _ts_to_ms(h, m, s, ms):
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms)


def _ms_to_ts(t: int) -> str:
    if t < 0:
        t = 0
    h, r = divmod(t, 3600000)
    m, r = divmod(r, 60000)
    s, ms = divmod(r, 1000)
    return '%02d:%02d:%02d,%03d' % (h, m, s, ms)


def fix_negative_timestamps(subtitles) -> int:
    """修复 ASR 输出的负毫秒时间码（如 00:00:00,-10）。
    起始为负时回退到前一条结束时间；结束为负/短于起始时补 2 秒。
    返回修复条数（就地修改 subtitles）。"""
    fixed = 0
    prev_end = 0
    for sub in subtitles:
        m = _SRT_TS_RE.match(sub.get('timestamp', '').strip())
        if not m:
            continue
        g = m.groups()
        start = _ts_to_ms(g[0], g[1], g[2], g[3])
        end = _ts_to_ms(g[4], g[5], g[6], g[7])
        changed = False
        if start < 0:
            start = prev_end
            changed = True
        if end <= start:
            end = start + 2000
            changed = True
        if changed:
            fixed += 1
            sub['timestamp'] = f'{_ms_to_ts(start)} --> {_ms_to_ts(end)}'
        prev_end = end
    return fixed


def fix_timeline_overlaps(subtitles) -> int:
    """保证时间轴严格递增不重叠（清理掉字幕后尤其需要）。
    返回调整条数（就地修改 subtitles）。"""
    adjusted = 0
    prev_end = 0
    for sub in subtitles:
        m = _SRT_TS_RE.match(sub.get('timestamp', '').strip())
        if not m:
            continue
        g = m.groups()
        start = _ts_to_ms(g[0], g[1], g[2], g[3])
        end = _ts_to_ms(g[4], g[5], g[6], g[7])
        if start < prev_end:
            start = prev_end
            adjusted += 1
        if end <= start + 100:
            end = start + 2000
            adjusted += 1
        sub['timestamp'] = f'{_ms_to_ts(start)} --> {_ms_to_ts(end)}'
        prev_end = end
    return adjusted


def parse_srt(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            content = f.read()
    except UnicodeDecodeError:
        # 非 UTF-8 字幕（常见为 GBK）按 GBK 宽容读取
        with open(file_path, 'r', encoding='gbk', errors='replace') as f:
            content = f.read()
    blocks = re.split(r'\n\n+', content.strip())
    subtitles = []
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            subtitles.append({'id': lines[0], 'timestamp': lines[1],
                              'text': '\n'.join(lines[2:])})
    return subtitles


def write_srt(subtitles, output_path: str):
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, sub in enumerate(subtitles):
            if i > 0:
                f.write('\n')
            f.write(f"{sub['id']}\n{sub['timestamp']}\n{sub['text']}\n")


# 句末标点（用于长句切分点评分）：强标点优先于弱标点
_SENTENCE_END_RE = re.compile(r'[。！？!?…]', re.UNICODE)


def _split_long_subtitle(sub, max_chars: int):
    """把一条超长字幕按标点/比例切成多条，时间按字符占比分配。
    切分点优先选句末标点之后，其次逗号/顿号，最后按比例硬切。"""
    text = sub.get('text', '').strip()
    ts_m = _SRT_TS_RE.match(sub.get('timestamp', '').strip())
    if not text or not ts_m or '\n' in text:
        return [sub]
    g = ts_m.groups()
    start = _ts_to_ms(g[0], g[1], g[2], g[3])
    end = _ts_to_ms(g[4], g[5], g[6], g[7])
    if end <= start:
        return [sub]

    # 找候选切分点：每个句末标点/逗号之后的位置
    cuts = []
    for mch in re.finditer(r'[。！？!?…、，,]', text):
        pos = mch.end()
        if pos < len(text):
            cuts.append(pos)
    # 贪心：从起点找不超过 max_chars 的最远切分点；没有则按比例硬切
    parts = []
    pos = 0
    n = len(text)
    while n - pos > max_chars:
        window_end = pos + max_chars
        best = None
        for c in cuts:
            if pos + 8 < c <= window_end:   # 避免切出过短的碎片
                best = c
        if best is None:
            # 硬切：按比例取时间中点附近
            best = min(n - 4, pos + max_chars)
        parts.append(text[pos:best].strip('、，,'))
        pos = best
    parts.append(text[pos:].strip('、，,'))
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return [sub]

    # 时间按字符占比分配
    total = sum(len(p) for p in parts)
    out = []
    t = start
    for i, p in enumerate(parts):
        dur = max(300, int((end - start) * len(p) / total))
        if i == len(parts) - 1:
            seg_end = end
        else:
            seg_end = min(end, t + dur)
        out.append({'id': '', 'timestamp': f'{_ms_to_ts(t)} --> {_ms_to_ts(seg_end)}',
                    'text': p})
        t = seg_end
    return out


def split_long_subtitles(subtitles, max_chars: int = 30):
    """输出端安全网：把超过 max_chars 的字幕按标点切成多条（返回新列表）。
    时间码按字符占比近似分配，误差通常远小于一帧。"""
    if max_chars <= 0:
        return subtitles, 0
    out = []
    split_count = 0
    for sub in subtitles:
        text = sub.get('text', '').strip()
        if len(text) > max_chars:
            pieces = _split_long_subtitle(sub, max_chars)
            if len(pieces) > 1:
                split_count += len(pieces)
            out.extend(pieces)
        else:
            out.append(sub)
    for i, s in enumerate(out, 1):
        s['id'] = str(i)
    return out, split_count


def _cue_span_ms(sub):
    """返回字幕条目的 (start_ms, end_ms)；时间码无法解析时返回 None。"""
    m = _SRT_TS_RE.match((sub.get("timestamp") or "").strip())
    if not m:
        return None
    g = m.groups()
    return (_ts_to_ms(g[0], g[1], g[2], g[3]),
            _ts_to_ms(g[4], g[5], g[6], g[7]))


def _build_translate_chunks(subtitles, max_lines: int = 3, max_chars: int = 120,
                            max_gap_ms: int = 1500):
    """把连续字幕合并成待翻译块，返回 [(start, end)]（end 为开区间）。

    ASR 常把一句话拆成多条短字幕，逐条翻译缺少完整句子语境，容易出现
    语序生硬、指代/词义判断错误；把 2~3 条一起送翻并按行回填能显著改善。
    合并上限：单块最多 max_lines 行 / max_chars 字；相邻字幕间隔超过
    max_gap_ms（换场/换人）时不合并。"""
    chunks = []
    total = len(subtitles)
    start = 0
    while start < total:
        end = start + 1
        first_text = (subtitles[start].get("text") or "").strip()
        cur_lines = max(1, len([ln for ln in first_text.splitlines() if ln.strip()]))
        cur_chars = len(first_text)
        while end < total:
            nxt = subtitles[end]
            nxt_text = (nxt.get("text") or "").strip()
            nxt_lines = max(1, len([ln for ln in nxt_text.splitlines() if ln.strip()]))
            if cur_lines + nxt_lines > max_lines or cur_chars + len(nxt_text) > max_chars:
                break
            prev_span = _cue_span_ms(subtitles[end - 1])
            nxt_span = _cue_span_ms(nxt)
            if prev_span and nxt_span and (nxt_span[0] - prev_span[1]) > max_gap_ms:
                break
            end += 1
            cur_lines += nxt_lines
            cur_chars += len(nxt_text)
        chunks.append((start, end))
        start = end
    return chunks


def _build_translate_background(subtitles, translated, start: int, end: int,
                                context_size: int,
                                context_use_translated: bool) -> str:
    """组装 [start, end) 这一块字幕的上下文背景。

    前文取最近 context_size 条（默认用已译文本，保证术语/称谓一致），
    后文取块后 context_size 条原文；每条内部的换行压成空格，避免模型
    把背景中的一条多行字幕误当成多条。"""
    if context_size <= 0:
        return ""
    total = len(subtitles)
    prev_lines, next_lines = [], []
    for j in range(max(0, start - context_size), start):
        src = translated[j].get("text") if context_use_translated else subtitles[j].get("text")
        line = (src or "").replace("\n", " ").strip()
        if line:
            prev_lines.append(line)
    for j in range(end, min(total, end + context_size)):
        line = (subtitles[j].get("text") or "").replace("\n", " ").strip()
        if line:
            next_lines.append(line)
    bg_blocks = []
    if prev_lines:
        prev_label = "[上文·译文]" if context_use_translated else "[上文·原文]"
        bg_blocks.append(prev_label + "\n" + "\n".join(prev_lines))
    if next_lines:
        bg_blocks.append("[下文·原文]\n" + "\n".join(next_lines))
    return "\n".join(bg_blocks)


def _split_translated_cue_lines(text: str):
    """把模型返回的整块译文拆成非空行列表（去掉每行首尾空白）。"""
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]


def translate_subtitles(subtitles, model: str, base_url: str, api_key: str,
                        target_lang: str, context_size: int, batch_size: int,
                        delay: float, on_progress=None, on_log=None,
                        check_stop=None, prompt_template: str = "",
                        source_lang: str = "", sampling: dict = None,
                        context_use_translated: bool = True):
    """批量翻译字幕（上下文感知 + 合块翻译 + 批次冷却）

    相邻 2~3 条短字幕会合并成一块一起送翻（见 _build_translate_chunks）：
    模型按行对应输出译文，再逐行回填到原字幕；若返回行数与原文不一致，
    自动回退为逐条翻译，保证不会错位。单条/单块失败不中断整个文件：
    保留原文、记录失败下标并继续；被 check_stop 中断时标记 stopped，
    由调用方丢弃半成品。

    上下文（背景信息）按块取前 context_size 条 + 后 context_size 条，分区标注：
      - 前文（上文）默认用「译文」，让术语/称谓在整片中保持一致（可关）；
      - 后文（下文）用「原文」，避免提前泄露译法。

    返回 dict:
      subtitles : 翻译后的字幕列表（失败/未及翻译的条目保留原文）
      failed    : 失败条目下标列表（0 起）
      stopped   : 是否被停止标志中断
    """
    translated = [s.copy() for s in subtitles]
    total = len(subtitles)
    failed = []
    stopped = False
    batch_size = max(1, int(batch_size or 1))
    next_delay_at = batch_size

    def report_progress(idx):
        if on_progress:
            on_progress(idx + 1, total)

    def translate_one(idx):
        """逐条翻译（单条字幕或合块失败的回退路径），成功返回 True。"""
        current = subtitles[idx]['text']
        background_text = _build_translate_background(
            subtitles, translated, idx, idx + 1, context_size, context_use_translated)
        try:
            translated_text = translate_text(
                current, base_url, model, api_key, background_text, target_lang,
                prompt_template=prompt_template, source_lang=source_lang,
                sampling=sampling, on_log=on_log)
        except Exception as e:
            failed.append(idx)
            if on_log:
                on_log(f"⚠ 翻译失败，保留原文 [{idx+1}/{total}]: {current}（{e}）")
            report_progress(idx)
            return False
        translated[idx]['text'] = translated_text
        report_progress(idx)
        if on_log:
            on_log(f"翻译: [{idx+1}/{total}] {current} → {translated_text}")
        return True

    for chunk_start, chunk_end in _build_translate_chunks(subtitles):
        if check_stop and check_stop():
            stopped = True
            break
        if chunk_end - chunk_start == 1:
            translate_one(chunk_start)
        else:
            chunk = subtitles[chunk_start:chunk_end]
            chunk_text = "\n".join((s.get('text') or '').strip() for s in chunk)
            expected_lines = sum(
                max(1, len([ln for ln in (s.get('text') or '').splitlines() if ln.strip()]))
                for s in chunk)
            background_text = _build_translate_background(
                subtitles, translated, chunk_start, chunk_end,
                context_size, context_use_translated)
            raw = None
            try:
                raw = translate_text(
                    chunk_text, base_url, model, api_key, background_text,
                    target_lang, prompt_template=prompt_template,
                    source_lang=source_lang, sampling=sampling, on_log=on_log)
            except Exception as e:
                if on_log:
                    on_log(f"⚠ 整块翻译失败，改为逐条重试 "
                           f"[{chunk_start + 1}-{chunk_end}/{total}]: {e}")
            out_lines = _split_translated_cue_lines(raw) if raw is not None else []
            if raw is not None and len(out_lines) == expected_lines:
                pos = 0
                for idx in range(chunk_start, chunk_end):
                    src = subtitles[idx]['text']
                    n_lines = max(1, len([ln for ln in src.splitlines() if ln.strip()]))
                    dst = "\n".join(out_lines[pos:pos + n_lines])
                    pos += n_lines
                    translated[idx]['text'] = dst
                    report_progress(idx)
                    if on_log:
                        on_log(f"翻译: [{idx+1}/{total}] {src} → {dst}")
            else:
                if raw is not None and on_log:
                    on_log(f"⚠ 整块译文行数不一致（原文 {expected_lines} 行 / "
                           f"译文 {len(out_lines)} 行），改为逐条翻译 "
                           f"[{chunk_start + 1}-{chunk_end}/{total}]")
                for idx in range(chunk_start, chunk_end):
                    if check_stop and check_stop():
                        stopped = True
                        break
                    translate_one(idx)

        if stopped:
            break
        if chunk_end >= next_delay_at and chunk_end < total:
            # 累计翻译条数达到批大小时冷却；批次末刚好被停止则直接退出
            if check_stop and check_stop():
                stopped = True
                break
            if delay > 0:
                time.sleep(delay)
            next_delay_at = ((chunk_end // batch_size) + 1) * batch_size

    return {"subtitles": translated, "failed": failed, "stopped": stopped}


# ---------------------------------------------------------------------------
# 主界面
# ---------------------------------------------------------------------------
class CrispASRGui:
    # 标签页索引：字幕转写 / 字幕翻译 / 实时翻译 / 声音克隆
    TAB_ASR, TAB_TRANS, TAB_LIVE, TAB_CLONE = 0, 1, 2, 3

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("crispasr 语音转字幕 (批量 + 翻译)")
        root.geometry("900x760")
        root.minsize(760, 640)

        self.main_models, self.aligner_models = scan_models()
        self.vad_models = scan_vad_models()

        self.process: subprocess.Popen | None = None       # crispasr 进程
        self.translate_server_proc: subprocess.Popen | None = None  # 本地字幕翻译服务（crispasr --server）
        self.translate_server_port: int = 0  # 本地字幕翻译服务当前监听的端口（自动分配）
        self.live_translate_proc: subprocess.Popen | None = None  # 实时翻译专用 crispasr 翻译服务
        self.live_capture_proc: subprocess.Popen | None = None    # 实时翻译指定麦克风时的 ffmpeg 采集进程
        self.running = False
        self.stop_flag = False
        self.log_queue = queue.Queue()
        self.ui_queue = queue.Queue()
        self.tmp_audio_path = None
        self.tmp_files = []           # 所有临时 wav（预处理产生），统一清理
        self.task_files = []          # 批量任务列表（绝对路径）
        self.trans_files = []         # 「字幕翻译」任务列表（SRT 绝对路径）
        # 实时翻译预览状态（主线程维护；_rt_session 用于丢弃旧会话的迟到回调）
        self._rt_session = 0
        self._rt_next_row = 1
        self._rt_final_count = 0
        self._rt_trans_count = 0
        self._rt_state = "未开始"
        self._rt_state_color = "gray"

        self._build_vars()
        self._build_ui()
        self._load_config()
        self._rebuild_model_lists()      # 合并外部导入的模型，刷新各下拉框
        if not self.local_translate_model.get().strip():
            # 未配置本地翻译模型时，默认选用 models 目录中的 Hy-MT3-1.8B
            self.local_translate_model.set(find_translate_model(self.extra_models))
        self._refresh_exe_status()
        self._refresh_ffmpeg_status()
        self._refresh_model_status()
        self._on_vad_toggle()
        self._on_translate_mode_change()
        self._sync_clone_model()
        self.root.after(100, self._poll_queues)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- 变量 ----------------
    def _build_vars(self):
        c = DEFAULT_CONFIG
        # 外部 crispasr.exe 路径（空 = 本目录下的 crispasr.exe）
        self.exe_path_var = tk.StringVar()
        self.exe_path_var.trace_add("write", lambda *_: self._refresh_exe_status())
        # ffmpeg.exe 路径（留空 = 自动从 PATH 查找；PATH 找不到时由此处手动指定）
        self.ffmpeg_path_var = tk.StringVar()
        self.ffmpeg_path_var.trace_add("write", lambda *_: self._refresh_ffmpeg_status())
        # 模型下载源（镜像站点）
        self.hf_endpoint_var = tk.StringVar(value=c.get("hf_endpoint", DEFAULT_HF_ENDPOINT))
        # 外部导入的模型（绝对路径）；_model_resolve：下拉框显示名（小写）→ 实际文件路径
        self.extra_models = []
        self._model_resolve = {}
        self.model_var = tk.StringVar()
        # 后端不再提供手动选择：完全按模型文件名自动推断（infer_backend）
        self.aligner_var = tk.StringVar()
        self.use_aligner_var = tk.BooleanVar(value=c["use_aligner"])

        self.lang_var = tk.StringVar(value=c["lang"])
        self.device_var = tk.StringVar(value=c["device"])
        self.threads_var = tk.StringVar(value=str(c["threads"]))

        self.use_vad_var = tk.BooleanVar(value=c["use_vad"])
        self.vad_model_var = tk.StringVar()
        self.vad_thresh_var = tk.StringVar(value=str(c["vad_thresh"]))

        # 防幻觉 / 防标点垃圾
        self.asr_clean_punct = tk.BooleanVar(value=c.get("asr_clean_punct", True))
        self.asr_max_punct_run = tk.IntVar(value=int(c.get("asr_max_punct_run", 2)))
        self.asr_vad_min_speech_ms = tk.IntVar(value=int(c.get("asr_vad_min_speech_ms", 500)))
        self.asr_vad_min_silence_ms = tk.IntVar(value=int(c.get("asr_vad_min_silence_ms", 200)))
        self.asr_vad_speech_pad_ms = tk.IntVar(value=int(c.get("asr_vad_speech_pad_ms", 60)))
        self.asr_vad_max_speech_s = tk.DoubleVar(value=float(c.get("asr_vad_max_speech_s", 12)))
        self.asr_max_segment_len = tk.IntVar(value=int(c.get("asr_max_segment_len", 30)))
        self.asr_no_fallback = tk.BooleanVar(value=c.get("asr_no_fallback", True))
        self.asr_suppress_nst = tk.BooleanVar(value=c.get("asr_suppress_nst", True))
        self.asr_lcs_dedup = tk.StringVar(value=c.get("asr_lcs_dedup", "on"))
        self.asr_lcs_min_length = tk.IntVar(value=int(c.get("asr_lcs_min_length", 3)))
        self.asr_split_on_punct = tk.BooleanVar(value=c.get("asr_split_on_punct", False))

        self.translate_enabled_var = tk.BooleanVar(value=c["translate_enabled"])
        self.translate_mode_var = tk.StringVar(value=c["translate_mode"])
        self.local_translate_model = tk.StringVar(value=c["local_translate_model"])
        self.local_translate_gpu_layers = tk.IntVar(value=c["local_translate_gpu_layers"])
        self.remote_api_url = tk.StringVar(value=c["remote_api_url"])
        self.remote_api_key = tk.StringVar(value=c["remote_api_key"])
        self.remote_model_name = tk.StringVar(value=c["remote_model_name"])
        self.target_lang = tk.StringVar(value=c["target_lang"])
        self.context_size = tk.IntVar(value=c["context_size"])
        self.translate_batch_size = tk.IntVar(value=c["translate_batch_size"])
        self.translate_delay = tk.DoubleVar(value=c["translate_delay"])
        self.context_use_translated = tk.BooleanVar(value=c.get("context_use_translated", True))
        self.translate_source_lang_var = tk.StringVar(
            value=c.get("translate_source_lang", "") or "跟随识别语言")

        # 实时翻译（两段式管线：流式 ASR → 固定 Hy-MT3-1.8B 翻译）
        self.live_asr_model_var = tk.StringVar()
        self.live_mic_var = tk.StringVar(value=LIVE_MIC_DEFAULT)
        self.live_mic_devices: list[str] = []   # ffmpeg dshow 枚举到的麦克风设备名
        self._live_mic_saved = ""               # 配置中保存的设备名（空 = 默认麦克风）
        self._live_mics_loaded = False          # 是否已自动枚举过麦克风
        self.live_lang_var = tk.StringVar(value="自动检测")
        self.live_target_lang_var = tk.StringVar(value="中文")
        # 实时翻译专用 VAD 断句参数（与「字幕转写」页相互独立）
        self.live_vad_model_var = tk.StringVar(value=c.get("live_vad_model", ""))
        self.live_vad_thresh_var = tk.StringVar(value=str(c.get("live_vad_thresh", "0.5")))
        self.live_vad_min_speech_ms = tk.IntVar(value=int(c.get("live_vad_min_speech_ms", 250)))
        self.live_vad_min_silence_ms = tk.IntVar(value=int(c.get("live_vad_min_silence_ms", 150)))
        self.live_vad_speech_pad_ms = tk.IntVar(value=int(c.get("live_vad_speech_pad_ms", 30)))
        self.live_vad_max_speech_s = tk.DoubleVar(value=float(c.get("live_vad_max_speech_s", 12.0)))

        # 声音克隆 (Qwen3-TTS)
        self.clone_backend_var = tk.StringVar(value="qwen3-tts")
        self.clone_model_var = tk.StringVar(value=c.get("clone_model", ""))
        self.clone_voice_path = tk.StringVar(value=c.get("clone_voice_path", ""))
        self.clone_ref_text_var = tk.StringVar(value=c.get("clone_ref_text", ""))
        self.clone_output_path = tk.StringVar(value=c.get("clone_output_path", ""))
        self.clone_target_lang_var = tk.StringVar(value=c.get("clone_target_lang", "") or "自动")
        self.clone_source_lang_var = tk.StringVar(value=c.get("clone_source_lang", "") or "自动")
        self.clone_consent_var = tk.BooleanVar(value=False)
        self.clone_models = scan_clone_models()

    # ---------------- UI ----------------
    def _build_ui(self):
        pad = {"padx": 10, "pady": 4}

        # ---- 标签页：字幕转写 + 字幕翻译 + 实时翻译 + 声音克隆 ----
        self.notebook = ttk.Notebook(self.root)

        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="字幕转写")
        inner = self._scrollable(tab)

        self._build_batch_tab(inner)
        self._build_asr_tab(inner)

        # 字幕翻译：独立的 SRT 任务列表 + 大模型翻译设置
        tab_trans = ttk.Frame(self.notebook)
        self.notebook.add(tab_trans, text="字幕翻译")
        self._build_trans_tab(self._scrollable(tab_trans))

        # ---- 实时翻译标签页（两段式：流式 ASR → 固定 Hy-MT3-1.8B 翻译） ----
        # 也放入可滚动区域：页面内容较高，窗口较矮时预览区也能通过滚动看到
        tab_live = ttk.Frame(self.notebook)
        self.notebook.add(tab_live, text="实时翻译")
        self._build_live_tab(self._scrollable(tab_live))

        # ---- 声音克隆标签页 ----
        tab_clone = ttk.Frame(self.notebook)
        tab_clone.columnconfigure(0, weight=1)
        tab_clone.rowconfigure(0, weight=1)
        self.notebook.add(tab_clone, text="声音克隆")
        self._build_clone_tab(tab_clone)

        # 标签页切换时，底部的「开始/停止/进度条」随之控制当前页工作
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # ---- 运行区（按钮）----
        frm_run = ttk.Frame(self.root)
        self.run_btn = ttk.Button(frm_run, text="开始处理", command=self._on_run)
        self.run_btn.pack(side="left")
        self.cancel_btn = ttk.Button(frm_run, text="停止", command=self._on_cancel,
                                     state="disabled")
        self.cancel_btn.pack(side="left", padx=8)
        self.progress_var = tk.StringVar(value="就绪")
        ttk.Label(frm_run, textvariable=self.progress_var, foreground="#333").pack(
            side="left", padx=4)

        # ---- 进度条（位于运行日志上方） ----
        frm_prog = ttk.Frame(self.root)
        self.progress = ttk.Progressbar(frm_prog, mode="determinate")
        self.progress.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.progress_pct = tk.StringVar(value="0%")
        ttk.Label(frm_prog, textvariable=self.progress_pct, width=6).pack(side="left")

        # ---- 日志 ----
        frm_log = ttk.LabelFrame(self.root, text="运行日志")
        self.log_text = tk.Text(frm_log, height=7, wrap="word", state="disabled",
                                font=("Consolas", 9))
        scroll = ttk.Scrollbar(frm_log, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=6)
        scroll.pack(side="right", fill="y", pady=6)

        # 底部控件先以 side="bottom" 从下往上 pack（日志 → 进度条 → 运行区），
        # 最后再 pack notebook 占用剩余空间；否则 notebook 的请求高度（取最高
        # 标签页的内容高度）超过窗口高度时，会把底部按钮挤出可见区
        frm_log.pack(side="bottom", fill="both", expand=True, padx=10, pady=(4, 10))
        frm_prog.pack(side="bottom", fill="x", padx=10, pady=(0, 2))
        frm_run.pack(side="bottom", fill="x", padx=10, pady=6)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(10, 0))

    def _scrollable(self, tab):
        """把标签页做成可纵向滚动的区域，返回其中的内容 Frame"""
        canvas = tk.Canvas(tab)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        inner = ttk.Frame(canvas)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        # 滚轮滚动：canvas 自身 + 内部所有子控件（Combobox/Listbox/Text 等会拦截
        # 滚轮事件，需递归绑定，统一交给 canvas 处理），并支持触控板纵向滚动。
        # 通过累积 delta，解决小幅度滚轮/触控板滚动没有反应的问题。
        wheel_accum = 0

        def _on_mousewheel(event):
            nonlocal wheel_accum
            if event.delta:
                wheel_accum += event.delta
                step = 120
                if abs(wheel_accum) >= step:
                    scroll_units = -int(wheel_accum / step)
                    canvas.yview_scroll(scroll_units, "units")
                    wheel_accum = 0
            elif event.num in (4, 5):  # Linux 上/下
                canvas.yview_scroll(-1 if event.num == 4 else 1, "units")
            return "break"

        canvas.bind("<MouseWheel>", _on_mousewheel)
        canvas.bind("<Button-4>", _on_mousewheel)
        canvas.bind("<Button-5>", _on_mousewheel)
        inner.bind("<MouseWheel>", _on_mousewheel)
        inner.bind("<Button-4>", _on_mousewheel)
        inner.bind("<Button-5>", _on_mousewheel)

        def _bind_wheel_all(widget):
            for child in widget.winfo_children():
                child.bind("<MouseWheel>", _on_mousewheel)
                child.bind("<Button-4>", _on_mousewheel)
                child.bind("<Button-5>", _on_mousewheel)
                _bind_wheel_all(child)

        # 必须在标签页内容构建完成后再统一绑定滚轮，否则悬停在子控件上时
        # 滚轮事件不会交给 canvas，会出现「滚轮只有第一次有效」的问题；
        # after_idle 会在本次界面构建（同步执行）全部结束后才运行
        self.root.after_idle(lambda: _bind_wheel_all(inner))
        return inner

    def _build_batch_tab(self, parent):
        pad = {"padx": 10, "pady": 4}

        frm_task = ttk.LabelFrame(parent, text="批量任务（媒体文件）")
        frm_task.pack(fill="x", padx=10, pady=(10, 4))

        btn_row = ttk.Frame(frm_task)
        btn_row.pack(fill="x", pady=(6, 2))
        ttk.Button(btn_row, text="添加文件...", command=self._add_files).pack(side="left", padx=(6, 4))
        ttk.Button(btn_row, text="添加目录...", command=self._add_directory).pack(side="left", padx=4)
        ttk.Button(btn_row, text="移除选中", command=self._remove_selected).pack(side="left", padx=4)
        ttk.Button(btn_row, text="清空", command=self._clear_tasks).pack(side="left", padx=4)
        ttk.Label(btn_row, text="支持: 音频/视频/SRT 字幕文件（.srt 仅翻译，不识别）",
                  foreground="gray").pack(side="left", padx=12)

        # 列表高度约为原 1/3（原 height=7 -> 约 3 行）
        list_frame = ttk.Frame(frm_task)
        list_frame.pack(fill="x", padx=6, pady=(0, 6))
        self.task_listbox = tk.Listbox(list_frame, selectmode="extended", height=3)
        list_scroll = ttk.Scrollbar(list_frame, command=self.task_listbox.yview)
        self.task_listbox.configure(yscrollcommand=list_scroll.set)
        self.task_listbox.pack(side="left", fill="x", expand=True)
        list_scroll.pack(side="right", fill="y")

    def _build_asr_tab(self, parent):
        pad = {"padx": 10, "pady": 4}

        # ---- 程序与模型区 ----
        frm_model = ttk.LabelFrame(parent, text="程序与模型设置")
        frm_model.pack(fill="x", padx=10, pady=(10, 4))
        frm_model.columnconfigure(1, weight=1)

        # crispasr.exe：默认使用本目录下的，也可导入外部版本
        ttk.Label(frm_model, text="crispasr.exe:").grid(row=0, column=0, sticky="e", **pad)
        ttk.Entry(frm_model, textvariable=self.exe_path_var).grid(
            row=0, column=1, columnspan=2, sticky="we", **pad)
        exe_btns = ttk.Frame(frm_model)
        exe_btns.grid(row=0, column=3, padx=(4, 0), sticky="w")
        ttk.Button(exe_btns, text="导入...", command=self._browse_exe).pack(side="left")
        ttk.Button(exe_btns, text="恢复默认", command=self._reset_exe).pack(side="left", padx=(4, 0))
        self.exe_status_lbl = ttk.Label(frm_model, text="", foreground="#555")
        self.exe_status_lbl.grid(row=1, column=0, columnspan=4, sticky="w", **pad)

        # ffmpeg：先自动在 PATH 中查找；PATH 找不到时在此手动选择
        ttk.Label(frm_model, text="ffmpeg.exe:").grid(row=2, column=0, sticky="e", **pad)
        ttk.Entry(frm_model, textvariable=self.ffmpeg_path_var).grid(
            row=2, column=1, columnspan=2, sticky="we", **pad)
        ff_btns = ttk.Frame(frm_model)
        ff_btns.grid(row=2, column=3, padx=(4, 0), sticky="w")
        ttk.Button(ff_btns, text="导入...", command=self._browse_ffmpeg).pack(side="left")
        ttk.Button(ff_btns, text="恢复自动", command=self._reset_ffmpeg).pack(side="left", padx=(4, 0))
        self.ffmpeg_status_lbl = ttk.Label(frm_model, text="", foreground="#555")
        self.ffmpeg_status_lbl.grid(row=3, column=0, columnspan=4, sticky="w", **pad)

        # ASR 模型 / 对齐器 / VAD / TTS 模型均可在线下载或导入外部文件
        ttk.Label(frm_model, text="ASR 模型:").grid(row=4, column=0, sticky="e", **pad)
        self.model_combo = ttk.Combobox(frm_model, textvariable=self.model_var,
                                        values=self.main_models, state="readonly", width=46)
        self.model_combo.grid(row=4, column=1, columnspan=2, sticky="we", **pad)
        ttk.Button(frm_model, text="模型管理...", command=self._open_model_manager).grid(
            row=4, column=3, padx=(4, 0), sticky="w")
        if self.main_models:
            self.model_var.set(self.main_models[0])
        self.model_combo.bind("<<ComboboxSelected>>", lambda e: self._refresh_model_status())

        ttk.Label(frm_model, text="对齐器:").grid(row=5, column=0, sticky="e", **pad)
        self.aligner_combo = ttk.Combobox(frm_model, textvariable=self.aligner_var,
                                          values=self.aligner_models, state="readonly", width=40)
        self.aligner_combo.grid(row=5, column=1, sticky="we", **pad)
        if self.aligner_models:
            self.aligner_var.set(self.aligner_models[0])
        self.aligner_check = ttk.Checkbutton(frm_model, text="使用对齐器(生成字幕时间戳)",
                                             variable=self.use_aligner_var,
                                             command=self._refresh_model_status)
        self.aligner_check.grid(row=5, column=2, columnspan=2, sticky="w", **pad)

        self.status_lbl = ttk.Label(frm_model, text="", foreground="#555")
        self.status_lbl.grid(row=6, column=0, columnspan=4, sticky="w", **pad)

        # ---- 识别参数区 ----
        frm_opt = ttk.LabelFrame(parent, text="识别参数")
        frm_opt.pack(fill="x", padx=10, pady=4)

        ttk.Label(frm_opt, text="语言:").grid(row=0, column=0, sticky="e", **pad)
        self.lang_combo = ttk.Combobox(
            frm_opt, textvariable=self.lang_var, state="readonly", width=12,
            values=[label for label, _ in LANGUAGES])
        self.lang_combo.current(0)
        self.lang_combo.grid(row=0, column=1, sticky="w", **pad)

        ttk.Label(frm_opt, text="设备:").grid(row=0, column=2, sticky="e", **pad)
        ttk.Combobox(frm_opt, textvariable=self.device_var, state="readonly", width=14,
                     values=["auto (自动)", "GPU (Vulkan)", "CPU"]).grid(
            row=0, column=3, sticky="w", **pad)

        ttk.Label(frm_opt, text="线程数:").grid(row=0, column=4, sticky="e", **pad)
        ttk.Spinbox(frm_opt, from_=1, to=64, textvariable=self.threads_var, width=6).grid(
            row=0, column=5, sticky="w", **pad)

        # ---- VAD ----
        ttk.Label(frm_opt, text="VAD:").grid(row=1, column=0, sticky="e", **pad)
        self.vad_check = ttk.Checkbutton(frm_opt, text="开启语音活动检测",
                                         variable=self.use_vad_var, command=self._on_vad_toggle)
        self.vad_check.grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(frm_opt, text="VAD 模型:").grid(row=1, column=2, sticky="e", **pad)
        vad_values = list(VAD_PRESETS)
        if self.vad_models:
            vad_values = list(self.vad_models) + vad_values
        self.vad_combo = ttk.Combobox(frm_opt, textvariable=self.vad_model_var,
                                      values=vad_values, state="disabled", width=20)
        if self.vad_models:
            self.vad_model_var.set(self.vad_models[0])
        else:
            self.vad_model_var.set("silero")
        self.vad_combo.grid(row=1, column=3, sticky="w", **pad)

        ttk.Label(frm_opt, text="阈值:").grid(row=1, column=4, sticky="e", **pad)
        self.vad_thresh = ttk.Spinbox(frm_opt, from_=0.1, to=0.9, increment=0.05,
                                      textvariable=self.vad_thresh_var, width=6, state="disabled")
        self.vad_thresh.grid(row=1, column=5, sticky="w", **pad)

        # ---- 防幻觉 / 防标点垃圾 ----
        frm_anti = ttk.LabelFrame(parent, text="防幻觉（防止识别结果变成一串标点）")
        frm_anti.pack(fill="x", padx=10, pady=4)

        # 每行一个子 Frame 靠左紧凑排列（小间距 pack），避免多列 grid 把行宽撑出窗口
        anti_r0 = ttk.Frame(frm_anti)
        anti_r0.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Checkbutton(anti_r0, text="清理纯标点字幕",
                        variable=self.asr_clean_punct).pack(side="left", padx=(0, 10))
        ttk.Label(anti_r0, text="重复标点保留:").pack(side="left")
        ttk.Spinbox(anti_r0, from_=1, to=5, textvariable=self.asr_max_punct_run,
                    width=4).pack(side="left", padx=(2, 10))
        ttk.Checkbutton(anti_r0, text="禁用温度回退(-nf)",
                        variable=self.asr_no_fallback).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(anti_r0, text="抑制非语音 token(-sns)",
                        variable=self.asr_suppress_nst).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(anti_r0, text="按标点切分(-sp)",
                        variable=self.asr_split_on_punct).pack(side="left")

        anti_r1 = ttk.Frame(frm_anti)
        anti_r1.pack(fill="x", padx=6, pady=2)
        ttk.Label(anti_r1, text="最短语音(ms):").pack(side="left")
        ttk.Spinbox(anti_r1, from_=0, to=5000, increment=50,
                    textvariable=self.asr_vad_min_speech_ms, width=7).pack(
            side="left", padx=(2, 10))
        ttk.Label(anti_r1, text="静音切段(ms):").pack(side="left")
        ttk.Spinbox(anti_r1, from_=0, to=3000, increment=50,
                    textvariable=self.asr_vad_min_silence_ms, width=7).pack(
            side="left", padx=(2, 10))
        ttk.Label(anti_r1, text="语音补边(ms):").pack(side="left")
        ttk.Spinbox(anti_r1, from_=0, to=1000, increment=10,
                    textvariable=self.asr_vad_speech_pad_ms, width=6).pack(
            side="left", padx=(2, 10))
        ttk.Label(anti_r1, text="最长语音段(秒):").pack(side="left")
        ttk.Spinbox(anti_r1, from_=2, to=120, increment=1,
                    textvariable=self.asr_vad_max_speech_s, width=5).pack(
            side="left", padx=(2, 0))

        anti_r2 = ttk.Frame(frm_anti)
        anti_r2.pack(fill="x", padx=6, pady=2)
        ttk.Label(anti_r2, text="单条最大字数:").pack(side="left")
        ttk.Spinbox(anti_r2, from_=0, to=200, increment=5,
                    textvariable=self.asr_max_segment_len, width=5).pack(
            side="left", padx=(2, 10))
        ttk.Label(anti_r2, text="跨块去重:").pack(side="left")
        ttk.Combobox(anti_r2, textvariable=self.asr_lcs_dedup, width=6,
                     state="readonly", values=["on", "off", "auto"]).pack(
            side="left", padx=(2, 10))
        ttk.Label(anti_r2, text="最小重复长度:").pack(side="left")
        ttk.Spinbox(anti_r2, from_=1, to=20,
                    textvariable=self.asr_lcs_min_length, width=5).pack(
            side="left", padx=(2, 0))

        ttk.Label(frm_anti, foreground="gray",
                  text="→ 静音/噪声段被模型「脑补」成标点串时，靠 VAD 过滤 + 去重 + 清理三道防线兜住"
                  ).pack(anchor="w", padx=6, pady=(2, 4))

        # ---- 转写后处理 ----
        frm_post = ttk.LabelFrame(parent, text="转写后处理")
        frm_post.pack(fill="x", padx=10, pady=(4, 10))
        ttk.Checkbutton(frm_post, text="转写完成后自动翻译字幕（生成 .zh.srt）",
                        variable=self.translate_enabled_var).grid(
            row=0, column=0, sticky="w", **pad)
        ttk.Label(frm_post, foreground="gray",
                  text="翻译引擎与提示词在「字幕翻译」选项卡中设置").grid(
            row=0, column=1, sticky="w", padx=(16, 10))

    def _build_trans_tab(self, parent):
        pad = {"padx": 10, "pady": 4}

        # ---- 批量任务（SRT 字幕）----
        frm_task = ttk.LabelFrame(parent, text="批量任务（SRT 字幕文件）")
        frm_task.pack(fill="x", padx=10, pady=(10, 4))

        btn_row = ttk.Frame(frm_task)
        btn_row.pack(fill="x", pady=(6, 2))
        ttk.Button(btn_row, text="添加字幕...", command=self._add_srt_files).pack(
            side="left", padx=(6, 4))
        ttk.Button(btn_row, text="添加目录...", command=self._add_srt_directory).pack(
            side="left", padx=4)
        ttk.Button(btn_row, text="移除选中", command=self._remove_selected_srt).pack(
            side="left", padx=4)
        ttk.Button(btn_row, text="清空", command=self._clear_srt_tasks).pack(side="left", padx=4)
        ttk.Label(btn_row, foreground="gray",
                  text="支持 .srt；每个文件翻译后另存为同名 .zh.srt").pack(side="left", padx=12)

        list_frame = ttk.Frame(frm_task)
        list_frame.pack(fill="x", padx=6, pady=(0, 6))
        self.trans_listbox = tk.Listbox(list_frame, selectmode="extended", height=3)
        list_scroll = ttk.Scrollbar(list_frame, command=self.trans_listbox.yview)
        self.trans_listbox.configure(yscrollcommand=list_scroll.set)
        self.trans_listbox.pack(side="left", fill="x", expand=True)
        list_scroll.pack(side="right", fill="y")

        # ---- 大模型翻译设置（「字幕转写」完成后的自动翻译也使用这里的设置）----
        trans_frame = ttk.LabelFrame(parent, text="大模型翻译设置")
        trans_frame.pack(fill="x", padx=10, pady=4)

        # 翻译引擎
        mode_row = ttk.Frame(trans_frame)
        mode_row.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(mode_row, text="翻译引擎:").pack(side="left")
        ttk.Radiobutton(mode_row, text="本地 crispasr", variable=self.translate_mode_var,
                        value="local", command=self._on_translate_mode_change).pack(
            side="left", padx=(8, 16))
        ttk.Radiobutton(mode_row, text="远程 LLM API", variable=self.translate_mode_var,
                        value="remote", command=self._on_translate_mode_change).pack(side="left")

        # 本地 crispasr 翻译服务
        self.local_frame = ttk.LabelFrame(
            trans_frame, text="本地 crispasr 翻译服务（crispasr --server --chat-model）", padding=6)
        self.local_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 4))

        ttk.Label(self.local_frame, text="翻译模型路径:").grid(row=0, column=0, sticky="e", pady=2)
        ttk.Entry(self.local_frame, textvariable=self.local_translate_model, width=46).grid(
            row=0, column=1, sticky="w", pady=2)
        ttk.Button(self.local_frame, text="浏览", command=lambda: self._browse_file_var(
            self.local_translate_model, [("GGUF 模型", "*.gguf"), ("所有文件", "*.*")])).grid(
            row=0, column=2, padx=(4, 0))

        ttk.Label(self.local_frame, text="GPU 层数:").grid(row=1, column=0, sticky="e", pady=2)
        ttk.Spinbox(self.local_frame, from_=-1, to=999, textvariable=self.local_translate_gpu_layers,
                    width=8).grid(row=1, column=1, sticky="w", pady=2)
        ttk.Label(self.local_frame, foreground="gray",
                  text="--chat-gpu-layers：-1 = 全部在 GPU，0 = 仅 CPU").grid(
            row=1, column=2, sticky="w", padx=(6, 0), pady=2)

        ttk.Label(self.local_frame, foreground="gray", justify="left", wraplength=760,
                  text="说明：用「字幕转写」页配置的 crispasr.exe 启动本地翻译服务"
                       "（--server --chat-model，OpenAI 兼容 /v1/chat/completions）；"
                       "端口自动分配空闲端口，批量翻译时自动启动/复用，整批结束后自动关闭").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # 远程 LLM API
        self.remote_frame = ttk.LabelFrame(trans_frame, text="远程 LLM API", padding=6)
        self.remote_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(0, 4))

        ttk.Label(self.remote_frame, text="API 地址:").grid(row=0, column=0, sticky="e", pady=2)
        ttk.Entry(self.remote_frame, textvariable=self.remote_api_url, width=46).grid(
            row=0, column=1, sticky="w", pady=2)

        ttk.Label(self.remote_frame, text="API Key:").grid(row=1, column=0, sticky="e", pady=2)
        ttk.Entry(self.remote_frame, textvariable=self.remote_api_key, width=46, show="*").grid(
            row=1, column=1, sticky="w", pady=2)

        ttk.Label(self.remote_frame, text="模型名称:").grid(row=2, column=0, sticky="e", pady=2)
        ttk.Entry(self.remote_frame, textvariable=self.remote_model_name, width=46).grid(
            row=2, column=1, sticky="w", pady=2)

        # 通用参数
        common_frame = ttk.LabelFrame(trans_frame, text="通用参数", padding=6)
        common_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(0, 4))

        ttk.Label(common_frame, text="目标语言:").grid(row=0, column=0, sticky="e", pady=2)
        ttk.Combobox(common_frame, textvariable=self.target_lang, width=14,
                     values=["简体中文", "繁體中文", "英语", "日语", "韩语"]).grid(
            row=0, column=1, sticky="w", pady=2)

        ttk.Label(common_frame, text="上下文感知(条):").grid(row=0, column=2, sticky="e", padx=(20, 0), pady=2)
        ttk.Spinbox(common_frame, from_=0, to=20, textvariable=self.context_size, width=6).grid(
            row=0, column=3, sticky="w", pady=2)

        ttk.Label(common_frame, text="翻译批大小:").grid(row=1, column=0, sticky="e", pady=2)
        ttk.Spinbox(common_frame, from_=1, to=100, textvariable=self.translate_batch_size,
                    width=6).grid(row=1, column=1, sticky="w", pady=2)

        ttk.Label(common_frame, text="批次冷却(秒):").grid(row=1, column=2, sticky="e", padx=(20, 0), pady=2)
        ttk.Spinbox(common_frame, from_=0.0, to=30.0, increment=0.1,
                    textvariable=self.translate_delay, width=6).grid(
            row=1, column=3, sticky="w", pady=2)

        ttk.Label(common_frame, text="源语言:").grid(row=2, column=0, sticky="e", pady=2)
        src_values = ["跟随识别语言"] + [l for l, c in LANGUAGES if c != "auto"]
        ttk.Combobox(common_frame, textvariable=self.translate_source_lang_var,
                     width=14, values=src_values).grid(row=2, column=1, sticky="w", pady=2)

        ttk.Checkbutton(common_frame, text="背景用已译上文（术语更一致）",
                        variable=self.context_use_translated).grid(
            row=2, column=2, columnspan=2, sticky="w", padx=(20, 0), pady=2)

        # 提示词模板（留空 = 使用内置默认）
        prompt_frame = ttk.LabelFrame(trans_frame, text="翻译提示词模板（留空使用内置默认）",
                                      padding=6)
        prompt_frame.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(4, 4))
        prompt_frame.columnconfigure(0, weight=1)

        ttk.Label(prompt_frame, text=(
            "可用占位符：{text} {background} {background_section} {bg_clause} "
            "{target_lang} {source_clause}"
        ), foreground="gray").grid(row=0, column=0, sticky="w", pady=(0, 4))

        self.prompt_text = tk.Text(prompt_frame, height=12, width=76, wrap="word")
        self.prompt_text.grid(row=1, column=0, sticky="ew")
        self.prompt_text.insert("1.0", DEFAULT_TRANSLATE_PROMPT)

        btn_prompt = ttk.Frame(prompt_frame)
        btn_prompt.grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Button(btn_prompt, text="恢复默认提示词",
                   command=self._reset_prompt_template).pack(side="left")
        ttk.Button(btn_prompt, text="预览最终提示词",
                   command=self._preview_prompt).pack(side="left", padx=(8, 0))

        # 检测服务器
        ttk.Button(trans_frame, text="检测翻译服务器", command=self._check_server).grid(
            row=5, column=0, columnspan=3, pady=(4, 2))
        self.server_status = ttk.Label(trans_frame, text="", foreground="gray")
        self.server_status.grid(row=6, column=0, columnspan=3, pady=(0, 4))

    def _build_live_tab(self, parent):
        pad = {"padx": 10, "pady": 4}

        # ---- 第 1 段：ASR（模型可选） ----
        frm_s1 = ttk.LabelFrame(parent, text="第 1 段 · 实时语音识别（ASR，模型可选）")
        frm_s1.pack(fill="x", padx=10, pady=(10, 4))
        frm_s1.columnconfigure(1, weight=1)

        ttk.Label(frm_s1, text="ASR 模型:").grid(row=0, column=0, sticky="e", **pad)
        self.live_asr_combo = ttk.Combobox(
            frm_s1, textvariable=self.live_asr_model_var, state="readonly",
            values=self.main_models, width=46)
        self.live_asr_combo.grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(frm_s1, text="模型管理...", command=self._open_model_manager).grid(
            row=0, column=2, padx=(4, 0), sticky="w")
        self.live_asr_combo.bind("<<ComboboxSelected>>", lambda e: self._refresh_live_status())

        ttk.Label(frm_s1, text="麦克风:").grid(row=1, column=0, sticky="e", **pad)
        self.live_mic_combo = ttk.Combobox(
            frm_s1, textvariable=self.live_mic_var, state="readonly",
            values=[LIVE_MIC_DEFAULT] + list(self.live_mic_devices), width=46)
        self.live_mic_combo.grid(row=1, column=1, sticky="we", **pad)
        ttk.Button(frm_s1, text="刷新设备", command=self._refresh_live_mics).grid(
            row=1, column=2, padx=(4, 0), sticky="w")

        ttk.Label(frm_s1, text="识别语言:").grid(row=2, column=0, sticky="e", **pad)
        self.live_lang_combo = ttk.Combobox(
            frm_s1, textvariable=self.live_lang_var, state="readonly", width=14,
            values=[label for label, _ in LANGUAGES])
        self.live_lang_combo.grid(row=2, column=1, sticky="w", **pad)
        self.live_asr_status_lbl = ttk.Label(
            frm_s1, text="", foreground="#555", justify="left", wraplength=680)
        self.live_asr_status_lbl.grid(row=3, column=0, columnspan=3, sticky="w", padx=10, pady=(0, 2))
        ttk.Label(
            frm_s1, foreground="gray", justify="left", wraplength=680,
            text="说明：实时识别固定开启 VAD 断句（说完一句即输出原文并送入翻译）；"
                 "指定麦克风由 ffmpeg dshow 采集 16kHz 单声道 PCM 后喂给 crispasr --stream"
                 "（ffmpeg 优先从 PATH 自动查找，找不到时在「字幕转写」页「程序与模型设置」中手动选择）；"
                 "GPU 设备 / 线程数沿用「字幕转写」页设置，VAD 断句参数在下方单独设置").grid(
            row=4, column=0, columnspan=3, sticky="w", padx=10, pady=(0, 4))

        # ---- VAD 断句参数（实时翻译页独立设置，不影响「字幕转写」页） ----
        frm_vad = ttk.LabelFrame(
            parent, text="VAD 断句参数（实时识别固定开启 VAD，静音超过「静音切段」即判定一句结束）")
        frm_vad.pack(fill="x", padx=10, pady=4)

        ttk.Label(frm_vad, text="VAD 模型:").grid(row=0, column=0, sticky="e", **pad)
        self.live_vad_combo = ttk.Combobox(
            frm_vad, textvariable=self.live_vad_model_var,
            values=list(self.vad_models) + list(VAD_PRESETS), width=26)
        self.live_vad_combo.grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(frm_vad, text="阈值:").grid(row=0, column=2, sticky="e", **pad)
        self.live_vad_thresh = ttk.Spinbox(
            frm_vad, from_=0.1, to=0.9, increment=0.05,
            textvariable=self.live_vad_thresh_var, width=6)
        self.live_vad_thresh.grid(row=0, column=3, sticky="w", **pad)

        ttk.Label(frm_vad, text="最短语音(ms):").grid(row=1, column=0, sticky="e", **pad)
        ttk.Spinbox(frm_vad, from_=0, to=5000, increment=50,
                    textvariable=self.live_vad_min_speech_ms, width=7).grid(
            row=1, column=1, sticky="w", **pad)
        ttk.Label(frm_vad, text="静音切段(ms):").grid(row=1, column=2, sticky="e", **pad)
        ttk.Spinbox(frm_vad, from_=0, to=3000, increment=50,
                    textvariable=self.live_vad_min_silence_ms, width=7).grid(
            row=1, column=3, sticky="w", **pad)

        ttk.Label(frm_vad, text="语音补边(ms):").grid(row=2, column=0, sticky="e", **pad)
        ttk.Spinbox(frm_vad, from_=0, to=1000, increment=10,
                    textvariable=self.live_vad_speech_pad_ms, width=6).grid(
            row=2, column=1, sticky="w", **pad)
        ttk.Label(frm_vad, text="最长语音段(秒):").grid(row=2, column=2, sticky="e", **pad)
        ttk.Spinbox(frm_vad, from_=2, to=120, increment=1,
                    textvariable=self.live_vad_max_speech_s, width=5).grid(
            row=2, column=3, sticky="w", **pad)

        ttk.Label(frm_vad, foreground="gray", justify="left", wraplength=740,
                  text="说明：对应 crispasr --vad 参数（-vm / -vt / -vspd / -vsd / -vp / -vmsd）；"
                       "「VAD 模型」可选 models 目录中的模型文件名，或直接输入内置预设名"
                       "（auto / silero / firered / marblenet / webrtc / whisper-vad）").grid(
            row=3, column=0, columnspan=4, sticky="w", padx=10, pady=(0, 4))

        # ---- 第 2 段：翻译（固定 Hy-MT3-1.8B） ----
        frm_s2 = ttk.LabelFrame(parent, text="第 2 段 · 实时翻译（翻译模型固定为 Hy-MT3-1.8B）")
        frm_s2.pack(fill="x", padx=10, pady=4)
        frm_s2.columnconfigure(1, weight=1)

        ttk.Label(frm_s2, text="翻译模型:").grid(row=0, column=0, sticky="e", **pad)
        self.live_trans_model_lbl = ttk.Label(frm_s2, text="", foreground="#555")
        self.live_trans_model_lbl.grid(row=0, column=1, columnspan=2, sticky="w", **pad)

        ttk.Label(frm_s2, text="翻译语言:").grid(row=1, column=0, sticky="e", **pad)
        ttk.Combobox(frm_s2, textvariable=self.live_target_lang_var, state="readonly",
                     width=12, values=[label for label, _ in LIVE_TRANSLATE_TARGETS]).grid(
            row=1, column=1, sticky="w", **pad)
        ttk.Label(frm_s2, text="翻译服务由 crispasr --server 提供，GPU 层数沿用「字幕翻译」页设置",
                  foreground="gray").grid(row=1, column=2, sticky="w", padx=(12, 10), pady=4)

        # ---- 实时预览：左原文 / 右译文 ----
        frm_prev = ttk.LabelFrame(parent, text="实时预览（原文 + 译文）")
        frm_prev.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        frm_prev.columnconfigure(0, weight=1, uniform="rtcol")
        frm_prev.columnconfigure(1, weight=1, uniform="rtcol")
        frm_prev.rowconfigure(1, weight=1)

        top = ttk.Frame(frm_prev)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(4, 2))
        self.rt_status_lbl = ttk.Label(top, text="● 未开始", foreground="gray")
        self.rt_status_lbl.pack(side="left")
        self.rt_clear_btn = ttk.Button(top, text="清空预览", command=self._on_live_clear)
        self.rt_clear_btn.pack(side="right")

        for col, (title, attr_name) in enumerate((
                ("原文（ASR 实时识别）", "rt_src_text"),
                ("译文（Hy-MT3-1.8B）", "rt_dst_text"))):
            box = ttk.LabelFrame(frm_prev, text=title, padding=4)
            box.grid(row=1, column=col, sticky="nsew",
                     padx=(6, 3) if col == 0 else (3, 6), pady=(0, 6))
            box.columnconfigure(0, weight=1)
            box.rowconfigure(0, weight=1)
            text_widget = tk.Text(box, wrap="word", state="disabled", height=12,
                                  font=("Microsoft YaHei", 10))
            text_widget.grid(row=0, column=0, sticky="nsew")
            sb = ttk.Scrollbar(box, command=text_widget.yview)
            sb.grid(row=0, column=1, sticky="ns")
            text_widget.configure(yscrollcommand=sb.set)
            setattr(self, attr_name, text_widget)
        self.rt_src_text.tag_configure("partial", foreground="#888888")
        self.rt_dst_text.tag_configure("error", foreground="#c0392b")

    def _build_clone_tab(self, parent):
        pad = {"padx": 10, "pady": 4}

        frm = ttk.LabelFrame(parent, text="声音克隆")
        frm.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 4))
        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(8, weight=1)

        # 授权确认
        ttk.Checkbutton(frm, text="我确认拥有该参考声音的克隆授权 (--i-have-rights)",
                        variable=self.clone_consent_var).grid(
            row=0, column=0, columnspan=3, sticky="w", **pad)

        # 参考音频（必选）
        ttk.Label(frm, text="参考音频:").grid(row=1, column=0, sticky="e", **pad)
        ttk.Entry(frm, textvariable=self.clone_voice_path, width=46).grid(
            row=1, column=1, sticky="we", **pad)
        ttk.Button(frm, text="浏览", command=lambda: self._browse_file_var(
            self.clone_voice_path, [("音频文件", "*.wav *.mp3 *.flac *.m4a *.ogg *.aac *.opus *.wma *.aiff"),
                                     ("所有文件", "*.*")])).grid(
            row=1, column=2, padx=(4, 0))

        # 参考文本（qwen3-tts 必填）
        self.clone_ref_text_label = ttk.Label(frm, text="参考文本 (必填):")
        self.clone_ref_text_label.grid(row=2, column=0, sticky="e", **pad)
        ttk.Entry(frm, textvariable=self.clone_ref_text_var, width=46).grid(
            row=2, column=1, sticky="we", **pad)
        self.clone_ref_text_hint = ttk.Label(frm, text="qwen3-tts 克隆必须提供参考音频的原文",
                                             foreground="gray", wraplength=170)
        self.clone_ref_text_hint.grid(row=2, column=2, sticky="w", padx=(4, 0))

        # 模型
        ttk.Label(frm, text="模型:").grid(row=5, column=0, sticky="e", **pad)
        self.clone_model_combo = ttk.Combobox(
            frm, textvariable=self.clone_model_var, state="readonly", width=46,
            values=["auto"] + self.clone_models)
        self.clone_model_combo.grid(row=5, column=1, sticky="we", **pad)
        ttk.Button(frm, text="模型管理...", command=self._open_model_manager).grid(
            row=5, column=2, padx=(4, 0))

        # 语言
        ttk.Label(frm, text="目标语言 (-tl):").grid(row=6, column=0, sticky="e", **pad)
        ttk.Combobox(frm, textvariable=self.clone_target_lang_var, state="readonly", width=14,
                     values=[lbl for lbl, _ in CLONE_LANGS]).grid(
            row=6, column=1, sticky="w", **pad)

        ttk.Label(frm, text="源语言 (-sl):").grid(row=7, column=0, sticky="e", **pad)
        ttk.Combobox(frm, textvariable=self.clone_source_lang_var, state="readonly", width=14,
                     values=[lbl for lbl, _ in CLONE_LANGS]).grid(
            row=7, column=1, sticky="w", **pad)

        # 要合成的文本（支持多行长文本，带滚动条）
        ttk.Label(frm, text="要合成的文本:").grid(row=8, column=0, sticky="ne", **pad)
        # 用独立容器占满列 1，Text 与滚动条都在容器内，
        # 保证输入框右侧始终紧贴滚动条（不再受列 2 宽度影响）
        text_container = ttk.Frame(frm)
        text_container.grid(row=8, column=1, sticky="nsew", **pad)
        text_container.columnconfigure(0, weight=1)
        text_container.rowconfigure(0, weight=1)
        self.clone_text = tk.Text(text_container, height=8, wrap="word",
                                  undo=True, font=("Microsoft YaHei", 9))
        self.clone_text.grid(row=0, column=0, sticky="nsew")
        clone_text_scroll = ttk.Scrollbar(text_container, command=self.clone_text.yview)
        clone_text_scroll.grid(row=0, column=1, sticky="ns")
        self.clone_text.configure(yscrollcommand=clone_text_scroll.set)
        frm.rowconfigure(8, weight=1)

        # 输出文件
        ttk.Label(frm, text="输出文件:").grid(row=9, column=0, sticky="e", **pad)
        ttk.Entry(frm, textvariable=self.clone_output_path, width=46).grid(
            row=9, column=1, sticky="we", **pad)
        ttk.Button(frm, text="浏览", command=self._browse_clone_output).grid(
            row=9, column=2, padx=(4, 0))

        # 说明：参考音频会自动预处理（24kHz/单声道/16-bit）
        self.clone_preprocess_hint = ttk.Label(
            frm, text="提示：参考音频会自动用 ffmpeg 转成标准 WAV（24kHz；单声道/16-bit）",
            foreground="gray")
        self.clone_preprocess_hint.grid(row=10, column=0, columnspan=3, sticky="w", **pad)

        # 说明：qwen3-tts 在 Vulkan 下产出乱音（#304/#337），固定 CPU 合成
        self.clone_gpu_note = ttk.Label(
            frm, text="提示：合成固定使用 CPU（qwen3-tts 在 Vulkan 下会产出乱音，#304/#337）",
            foreground="orange")
        self.clone_gpu_note.grid(row=11, column=0, columnspan=3, sticky="w", **pad)

    def _clone_talkers_for(self, backend):
        """返回给定后端匹配的本地 talker 模型文件名列表"""
        b = backend.lower()
        if b.startswith("qwen3-tts"):
            # 0.6B talker（tokenizer/voice 已在扫描时排除）
            return [m for m in self.clone_models
                    if "qwen3-tts" in m.lower() and "0.6b" in m.lower()]
        return []

    def _sync_clone_model(self):
        """刷新模型下拉与默认选中"""
        candidates = self._clone_talkers_for(self.clone_backend_var.get())
        self.clone_model_combo["values"] = ["auto"] + candidates

        prefer = "qwen3-tts-12hz-0.6b-base-q8_0.gguf"

        chosen = "auto"
        if prefer in candidates:
            chosen = prefer
        else:
            # 兜底：优先 q8_0，其次取第一个
            for c in candidates:
                if "q8_0" in c.lower():
                    chosen = c
                    break
            if chosen == "auto" and candidates:
                chosen = candidates[0]
        self.clone_model_var.set(chosen)

    def _browse_clone_output(self):
        path = filedialog.asksaveasfilename(
            title="选择输出文件", defaultextension=".wav",
            initialfile="tts_output.wav",
            filetypes=[("WAV 音频", "*.wav"), ("MP3 音频", "*.mp3"),
                       ("所有文件", "*.*")])
        if path:
            self.clone_output_path.set(path)

    # ---------------- 状态刷新 ----------------
    def _refresh_model_status(self):
        model = self.model_var.get()
        if not model:
            self.status_lbl.config(text="未找到 ASR 模型，请点击「模型管理」下载或导入")
            return
        backend = infer_backend(model)

        aligner_note = ""
        if self.use_aligner_var.get() and self.aligner_var.get():
            aligner_note = f"  |  对齐器: {self.aligner_var.get()} (生成句子级字幕时间戳)"
        if backend == "haas":
            aligner_note += "  |  日语专用，自带词级时间戳"

        if backend in ALIGNER_REQUIRED_BACKENDS and not self.use_aligner_var.get():
            self.status_lbl.config(
                text=f"主模型: {model}  推测后端: {backend}{aligner_note}"
                     "  ⚠ 该后端无原生时间戳，需勾选对齐器", foreground="#c0392b")
        else:
            self.status_lbl.config(
                text=f"主模型: {model}  推测后端: {backend}{aligner_note}", foreground="#555")

    def _refresh_live_status(self):
        """刷新「实时翻译」页的 ASR 模型提示与固定 Hy-MT3-1.8B 模型状态"""
        if not hasattr(self, "live_trans_model_lbl"):
            return
        path = find_translate_model(self.extra_models)
        if path:
            self.live_trans_model_lbl.config(
                text=f"{TRANSLATE_MODEL_LABEL}（固定） · 已找到: {os.path.basename(path)}",
                foreground="green")
        else:
            self.live_trans_model_lbl.config(
                text=f"{TRANSLATE_MODEL_LABEL}（固定） · 未找到 "
                     f"{TRANSLATE_MODEL_LABEL}*.gguf（请放入 models 目录）",
                foreground="#c0392b")
        model = self.live_asr_model_var.get()
        if not model:
            self.live_asr_status_lbl.config(
                text="未找到 ASR 模型，请点击「模型管理」下载或导入", foreground="#c0392b")
        else:
            backend = infer_backend(model)
            note = ("（实时流式识别仅输出文本、不需要对齐器，按 VAD 断句）"
                    if backend in ALIGNER_REQUIRED_BACKENDS else
                    ("（日语专用，自带词级时间戳）" if backend == "haas" else ""))
            self.live_asr_status_lbl.config(
                text=f"推测后端: {backend}{note}", foreground="#555")

    def _on_vad_toggle(self):
        enabled = self.use_vad_var.get()
        self.vad_combo.config(state="readonly" if enabled else "disabled")
        self.vad_thresh.config(state="normal" if enabled else "disabled")

    def _on_translate_mode_change(self):
        is_local = self.translate_mode_var.get() == "local"
        if is_local:
            self.remote_frame.grid_remove()
            self.local_frame.grid()
        else:
            self.local_frame.grid_remove()
            self.remote_frame.grid()

    # ---------------- 配置持久化 ----------------
    def _prompt_template(self) -> str:
        """读取提示词编辑框内容；为空时回落到内置默认模板"""
        try:
            return self.prompt_text.get("1.0", "end").strip()
        except Exception:
            return ""

    def _reset_prompt_template(self):
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", DEFAULT_TRANSLATE_PROMPT)
        self._log("已恢复默认翻译提示词")

    def _preview_prompt(self):
        """用一段示例文本预览最终发送给模型的提示词"""
        sample = "今日はいい天気ですね。"
        bg = "[上文·译文]\n朝からずっと降っていた。\n[下文·原文]\n一緒に出かけるか。"
        preview = build_translate_prompt(sample, bg, self.target_lang.get(),
                                         self._resolve_source_lang(),
                                         self._prompt_template())
        messagebox.showinfo("提示词预览", preview)

    def _resolve_source_lang(self) -> str:
        """返回源语言全称（Hy-MT3 要求用语言全称）；无法确定时返回空串"""
        sel = self.translate_source_lang_var.get().strip()
        if sel and sel != "跟随识别语言":
            return sel
        code = self._lang_code()
        if code == "auto":
            return ""
        for label, c in LANGUAGES:
            if c == code:
                return label
        return ""

    def _load_config(self):
        if not os.path.isfile(CONFIG_PATH):
            return
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
        except Exception:
            return
        self.lang_var.set(cfg.get("lang", self.lang_var.get()))
        self.device_var.set(cfg.get("device", self.device_var.get()))
        self.threads_var.set(str(cfg.get("threads", self.threads_var.get())))
        self.use_vad_var.set(bool(cfg.get("use_vad", self.use_vad_var.get())))
        if cfg.get("asr_model"):
            self.model_var.set(cfg["asr_model"])    # 恢复上次选中的主模型
        if cfg.get("vad_model"):
            self.vad_model_var.set(cfg["vad_model"])
        self.vad_thresh_var.set(str(cfg.get("vad_thresh", self.vad_thresh_var.get())))
        self.asr_clean_punct.set(bool(cfg.get("asr_clean_punct", True)))
        self.asr_max_punct_run.set(int(cfg.get("asr_max_punct_run", 2)))
        self.asr_vad_min_speech_ms.set(int(cfg.get("asr_vad_min_speech_ms", 500)))
        self.asr_vad_min_silence_ms.set(int(cfg.get("asr_vad_min_silence_ms", 200)))
        self.asr_vad_speech_pad_ms.set(int(cfg.get("asr_vad_speech_pad_ms", 60)))
        self.asr_vad_max_speech_s.set(float(cfg.get("asr_vad_max_speech_s", 12)))
        self.asr_max_segment_len.set(int(cfg.get("asr_max_segment_len", 30)))
        self.asr_no_fallback.set(bool(cfg.get("asr_no_fallback", True)))
        self.asr_suppress_nst.set(bool(cfg.get("asr_suppress_nst", True)))
        self.asr_lcs_dedup.set(cfg.get("asr_lcs_dedup", "on"))
        self.asr_lcs_min_length.set(int(cfg.get("asr_lcs_min_length", 3)))
        self.asr_split_on_punct.set(bool(cfg.get("asr_split_on_punct", False)))
        self.use_aligner_var.set(bool(cfg.get("use_aligner", self.use_aligner_var.get())))
        self.translate_enabled_var.set(bool(cfg.get("translate_enabled", True)))
        self.translate_mode_var.set(cfg.get("translate_mode", "local"))
        self.local_translate_model.set(cfg.get("local_translate_model", ""))
        self.local_translate_gpu_layers.set(int(cfg.get("local_translate_gpu_layers", -1)))
        self.remote_api_url.set(cfg.get("remote_api_url", ""))
        self.remote_api_key.set(cfg.get("remote_api_key", ""))
        self.remote_model_name.set(cfg.get("remote_model_name", ""))
        self.target_lang.set(cfg.get("target_lang", "简体中文"))
        self.context_size.set(int(cfg.get("context_size", 5)))
        self.context_use_translated.set(bool(cfg.get("context_use_translated", True)))
        self.translate_source_lang_var.set(cfg.get("translate_source_lang", "") or "跟随识别语言")
        tpl = cfg.get("translate_prompt", "") or ""
        if tpl:
            try:
                self.prompt_text.delete("1.0", "end")
                self.prompt_text.insert("1.0", tpl)
            except Exception:
                pass
        self.translate_batch_size.set(int(cfg.get("translate_batch_size", 3)))
        self.translate_delay.set(float(cfg.get("translate_delay", 0.2)))
        # 实时翻译
        if cfg.get("live_asr_model"):
            self.live_asr_model_var.set(cfg["live_asr_model"])
        self._live_mic_saved = str(cfg.get("live_mic_device", "") or "")
        self.live_mic_var.set(self._live_mic_saved or LIVE_MIC_DEFAULT)
        live_code = cfg.get("live_source_lang") or cfg.get("lang") or "auto"
        for label, code in LANGUAGES:
            if code == live_code:
                self.live_lang_var.set(label)
                break
        live_tgt = cfg.get("live_target_lang") or "中文"
        if live_tgt in dict(LIVE_TRANSLATE_TARGETS):
            self.live_target_lang_var.set(live_tgt)
        # 实时翻译专用 VAD 断句参数
        self.live_vad_model_var.set(str(cfg.get("live_vad_model", "") or ""))
        self.live_vad_thresh_var.set(str(cfg.get("live_vad_thresh", "0.5")))
        self.live_vad_min_speech_ms.set(int(cfg.get("live_vad_min_speech_ms", 250)))
        self.live_vad_min_silence_ms.set(int(cfg.get("live_vad_min_silence_ms", 150)))
        self.live_vad_speech_pad_ms.set(int(cfg.get("live_vad_speech_pad_ms", 30)))
        self.live_vad_max_speech_s.set(float(cfg.get("live_vad_max_speech_s", 12.0)))
        # 声音克隆（后端固定 qwen3-tts，无需从配置恢复）
        self.clone_model_var.set(cfg.get("clone_model", ""))
        self.clone_voice_path.set(cfg.get("clone_voice_path", ""))
        self.clone_ref_text_var.set(cfg.get("clone_ref_text", ""))
        self.clone_output_path.set(cfg.get("clone_output_path", ""))
        self.clone_target_lang_var.set(cfg.get("clone_target_lang", "") or "自动")
        self.clone_source_lang_var.set(cfg.get("clone_source_lang", "") or "自动")
        # 外部 crispasr.exe / 模型下载源 / 外部导入的模型
        self.exe_path_var.set(cfg.get("crispasr_exe_path", "") or "")
        self.ffmpeg_path_var.set(cfg.get("ffmpeg_path", "") or "")
        self.hf_endpoint_var.set(cfg.get("hf_endpoint") or DEFAULT_HF_ENDPOINT)
        self.extra_models = []
        extra = cfg.get("extra_models")
        for p in (extra if isinstance(extra, list) else []):
            p = str(p)
            p = os.path.normpath(p if os.path.isabs(p) else os.path.join(APP_DIR, p))
            if p not in self.extra_models:
                self.extra_models.append(p)
        # 语言下拉恢复
        for i, (label, code) in enumerate(LANGUAGES):
            if code == self.lang_var.get():
                self.lang_combo.current(i)
                break

    def _save_config(self):
        cfg = {
            "lang": self._lang_code(),
            "device": self.device_var.get(),
            "threads": self.threads_var.get(),
            "asr_model": self.model_var.get(),      # 记住选中的主模型
            "use_vad": self.use_vad_var.get(),
            "vad_model": self.vad_model_var.get(),
            "vad_thresh": self.vad_thresh_var.get(),
            "asr_clean_punct": self.asr_clean_punct.get(),
            "asr_max_punct_run": self.asr_max_punct_run.get(),
            "asr_vad_min_speech_ms": self.asr_vad_min_speech_ms.get(),
            "asr_vad_min_silence_ms": self.asr_vad_min_silence_ms.get(),
            "asr_vad_speech_pad_ms": self.asr_vad_speech_pad_ms.get(),
            "asr_vad_max_speech_s": float(self.asr_vad_max_speech_s.get() or 0),
            "asr_max_segment_len": self.asr_max_segment_len.get(),
            "asr_no_fallback": self.asr_no_fallback.get(),
            "asr_suppress_nst": self.asr_suppress_nst.get(),
            "asr_lcs_dedup": self.asr_lcs_dedup.get(),
            "asr_lcs_min_length": self.asr_lcs_min_length.get(),
            "asr_split_on_punct": self.asr_split_on_punct.get(),
            "use_aligner": self.use_aligner_var.get(),
            "translate_enabled": self.translate_enabled_var.get(),
            "translate_mode": self.translate_mode_var.get(),
            "local_translate_model": self.local_translate_model.get(),
            "local_translate_gpu_layers": _var_int(self.local_translate_gpu_layers, -1),
            "remote_api_url": self.remote_api_url.get(),
            "remote_api_key": self.remote_api_key.get(),
            "remote_model_name": self.remote_model_name.get(),
            "target_lang": self.target_lang.get(),
            "context_size": self.context_size.get(),
            "context_use_translated": self.context_use_translated.get(),
            "translate_batch_size": self.translate_batch_size.get(),
            "translate_delay": self.translate_delay.get(),
            "translate_prompt": ("" if self._prompt_template() == DEFAULT_TRANSLATE_PROMPT
                                 else self._prompt_template()),
            "translate_source_lang": ("" if self.translate_source_lang_var.get() == "跟随识别语言"
                                      else self.translate_source_lang_var.get()),
            "live_asr_model": self.live_asr_model_var.get(),
            "live_mic_device": self._live_mic_device(),
            "live_source_lang": self._live_lang_code(),
            "live_target_lang": self.live_target_lang_var.get(),
            "live_vad_model": self.live_vad_model_var.get().strip(),
            "live_vad_thresh": self.live_vad_thresh_var.get().strip(),
            "live_vad_min_speech_ms": _var_int(self.live_vad_min_speech_ms, 250),
            "live_vad_min_silence_ms": _var_int(self.live_vad_min_silence_ms, 150),
            "live_vad_speech_pad_ms": _var_int(self.live_vad_speech_pad_ms, 30),
            "live_vad_max_speech_s": _var_float(self.live_vad_max_speech_s, 12.0),
            "clone_backend": self.clone_backend_var.get(),
            "clone_model": self.clone_model_var.get(),
            "clone_voice_path": self.clone_voice_path.get(),
            "clone_ref_text": self.clone_ref_text_var.get(),
            "clone_output_path": self.clone_output_path.get(),
            "clone_target_lang": self.clone_target_lang_var.get(),
            "clone_source_lang": self.clone_source_lang_var.get(),
            "crispasr_exe_path": self.exe_path_var.get().strip(),
            "ffmpeg_path": self.ffmpeg_path_var.get().strip(),
            "extra_models": list(self.extra_models),
            "hf_endpoint": self.hf_endpoint_var.get().strip() or DEFAULT_HF_ENDPOINT,
        }
        try:
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # ---------------- 任务列表操作 ----------------
    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="选择媒体文件",
            filetypes=[("媒体文件", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.opus *.wma "
                                    "*.mp4 *.mkv *.mov *.avi *.flv *.wmv *.ts *.m4v *.mpg *.webm"),
                       ("字幕文件", "*.srt"),
                       ("所有文件", "*.*")])
        for p in paths:
            self._add_task_file(p)

    def _add_directory(self):
        directory = filedialog.askdirectory(title="选择目录")
        if not directory:
            return
        for name in sorted(os.listdir(directory)):
            ext = os.path.splitext(name)[1].lower()
            if ext in MEDIA_EXTS or ext == ".srt":
                self._add_task_file(os.path.join(directory, name))

    def _add_task_file(self, path: str):
        path = os.path.normpath(path)
        if path in self.task_files:
            return
        self.task_files.append(path)
        self.task_listbox.insert("end", path)

    def _remove_selected(self):
        for idx in reversed(self.task_listbox.curselection()):
            self.task_listbox.delete(idx)
            del self.task_files[idx]

    def _clear_tasks(self):
        self.task_listbox.delete(0, "end")
        self.task_files.clear()

    # 「字幕翻译」任务列表（仅 .srt）
    def _add_srt_files(self):
        paths = filedialog.askopenfilenames(
            title="选择 SRT 字幕文件",
            filetypes=[("字幕文件", "*.srt"), ("所有文件", "*.*")])
        for p in paths:
            self._add_srt_task(p)

    def _add_srt_directory(self):
        directory = filedialog.askdirectory(title="选择目录（添加其中的 .srt 字幕）")
        if not directory:
            return
        for name in sorted(os.listdir(directory)):
            if name.lower().endswith(".srt"):
                self._add_srt_task(os.path.join(directory, name))

    def _add_srt_task(self, path: str):
        path = os.path.normpath(path)
        if path not in self.trans_files:
            self.trans_files.append(path)
            self.trans_listbox.insert("end", path)

    def _remove_selected_srt(self):
        for idx in reversed(self.trans_listbox.curselection()):
            self.trans_listbox.delete(idx)
            del self.trans_files[idx]

    def _clear_srt_tasks(self):
        self.trans_listbox.delete(0, "end")
        self.trans_files.clear()

    def _browse_file_var(self, var, filetypes=None):
        path = filedialog.askopenfilename(filetypes=filetypes or [("所有文件", "*.*")])
        if path:
            var.set(path)

    # ---------------- 外部程序 / 外部模型 ----------------
    def _exe_path(self) -> str:
        """当前生效的 crispasr.exe 路径（留空 = 本目录下的 crispasr.exe）"""
        p = self.exe_path_var.get().strip()
        if not p:
            return EXE_PATH
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(APP_DIR, p))

    def _refresh_exe_status(self):
        if not hasattr(self, "exe_status_lbl"):
            return
        path = self._exe_path()
        if os.path.isfile(path):
            self.exe_status_lbl.config(text=f"● 已找到: {path}", foreground="green")
        else:
            self.exe_status_lbl.config(
                text=f"● 未找到 crispasr.exe: {path}（请点击「导入」选择）", foreground="#c0392b")

    def _browse_exe(self):
        """导入外部 crispasr.exe"""
        path = filedialog.askopenfilename(
            title="选择 crispasr.exe",
            filetypes=[("crispasr", "crispasr*.exe"), ("可执行文件", "*.exe"), ("所有文件", "*.*")])
        if path:
            self.exe_path_var.set(os.path.abspath(path))
            self._save_config()
            self._log(f"已导入外部 crispasr.exe: {path}")

    def _reset_exe(self):
        self.exe_path_var.set("")
        self._save_config()
        self._log(f"已恢复默认程序: {EXE_PATH}")

    # ---------------- ffmpeg 路径 ----------------
    def _ffmpeg_path(self) -> str:
        """当前生效的 ffmpeg.exe：优先 PATH 自动查找，找不到时用手动指定的路径；都没有返回空串"""
        return resolve_ffmpeg(self.ffmpeg_path_var.get())

    def _refresh_ffmpeg_status(self):
        if not hasattr(self, "ffmpeg_status_lbl"):
            return
        manual = (self.ffmpeg_path_var.get() or "").strip()
        path = resolve_ffmpeg(manual)
        if not path:
            self.ffmpeg_status_lbl.config(
                text="● 未找到 ffmpeg：请将其加入 PATH，或点击「导入...」手动选择 ffmpeg.exe",
                foreground="#c0392b")
        elif shutil.which("ffmpeg"):
            self.ffmpeg_status_lbl.config(
                text=f"● 已在 PATH 中自动找到: {path}", foreground="green")
        else:
            self.ffmpeg_status_lbl.config(
                text=f"● 已找到（手动指定）: {path}", foreground="green")

    def _browse_ffmpeg(self):
        """手动选择 ffmpeg.exe（PATH 中找不到 ffmpeg 时使用）"""
        path = filedialog.askopenfilename(
            title="选择 ffmpeg.exe",
            filetypes=[("ffmpeg", "ffmpeg*.exe"), ("可执行文件", "*.exe"),
                       ("所有文件", "*.*")])
        if path:
            self.ffmpeg_path_var.set(os.path.abspath(path))
            self._save_config()
            self._log(f"已选择 ffmpeg.exe: {path}")

    def _reset_ffmpeg(self):
        """清空手动路径，恢复自动从 PATH 查找"""
        self.ffmpeg_path_var.set("")
        self._save_config()
        path = self._ffmpeg_path()
        self._log(f"已恢复自动查找 ffmpeg（PATH）: {path or '未找到'}")

    def _require_ffmpeg(self, purpose: str) -> bool:
        """需要 ffmpeg 的操作启动前校验：PATH 自动找，没有时提示手动选择"""
        if self._ffmpeg_path():
            return True
        messagebox.showerror(
            "错误", f"未找到 ffmpeg，无法{purpose}。\n\n"
                     "请将 ffmpeg 加入 PATH 自动识别，或在「字幕转写」页「程序与模型设置」中"
                     "点击「导入...」手动选择 ffmpeg.exe")
        return False

    def _rebuild_model_lists(self):
        """重新扫描 models 目录并合并外部导入的模型，刷新各下拉框（尽量保持原选择）"""
        lists = collect_model_lists(self.extra_models)
        self.main_models = [d for d, _ in lists["asr"]]
        self.aligner_models = [d for d, _ in lists["aligner"]]
        self.vad_models = [d for d, _ in lists["vad"]]
        self.clone_models = [d for d, _ in lists["clone"]]
        self._model_resolve = {}
        for group in lists.values():
            for disp, path in group:
                self._model_resolve[disp.lower()] = path

        self.model_combo["values"] = self.main_models
        self.aligner_combo["values"] = self.aligner_models
        self.vad_combo["values"] = self.vad_models + VAD_PRESETS
        for var, values, fallback in (
                (self.model_var, self.main_models, ""),
                (self.aligner_var, self.aligner_models, ""),
                (self.vad_model_var, self.vad_models + VAD_PRESETS, "silero")):
            if var.get() not in values:
                var.set(values[0] if values else fallback)
        # 实时翻译页的 ASR 模型下拉与主界面共用同一模型列表
        self.live_asr_combo["values"] = self.main_models
        if self.live_asr_model_var.get() not in self.main_models:
            fallback = (self.model_var.get() if self.model_var.get() in self.main_models
                        else (self.main_models[0] if self.main_models else ""))
            self.live_asr_model_var.set(fallback)
        # 实时翻译页的 VAD 模型下拉与「字幕转写」页共用同一批 VAD 模型/预设
        live_vad_values = self.vad_models + VAD_PRESETS
        self.live_vad_combo["values"] = live_vad_values
        if self.live_vad_model_var.get() not in live_vad_values:
            # 未选择/选择已失效时：优先 silero 模型文件，其次第一个本地 VAD，最后内置预设 silero
            self.live_vad_model_var.set(
                next((n for n in self.vad_models if "silero" in n.lower()),
                     self.vad_models[0] if self.vad_models else "silero"))
        self._sync_clone_model()
        self._refresh_model_status()
        self._refresh_live_status()

    def _model_path(self, value: str) -> str:
        """下拉框显示名 → 模型文件的实际路径（外部导入的模型不在 models 目录）；未知返回空串"""
        return self._model_resolve.get((value or "").strip().lower(), "")

    def _is_external_model(self, path: str) -> bool:
        """模型文件是否位于 models 目录之外"""
        path = os.path.normcase(os.path.abspath(path))
        models = os.path.normcase(os.path.abspath(MODELS_DIR))
        return not path.startswith(models.rstrip("\\/") + os.sep)

    def _check_model_file(self, value: str, label: str) -> bool:
        """运行前校验下拉框选中的模型文件仍然存在"""
        path = self._model_path(value)
        if path and os.path.isfile(path):
            return True
        messagebox.showerror(
            "错误", f"{label}文件不存在：\n{path or value}\n\n请在「模型管理」中重新下载或导入")
        return False

    def _open_model_manager(self):
        if self.running:
            messagebox.showwarning("提示", "任务处理中，请等待完成后再管理模型")
            return
        ModelManagerDialog(self)

    # ---------------- 服务器检测 ----------------
    def _check_server(self):
        """检测翻译服务器：远程查 /models；本地检查配置与当前已启动的服务"""
        if self.translate_mode_var.get() == "local":
            exe = self._exe_path()
            if not os.path.isfile(exe):
                self.server_status.config(text=f"● 未找到 crispasr.exe: {exe}", foreground="red")
                return
            model = self.local_translate_model.get().strip()
            if not model or not os.path.isfile(model):
                self.server_status.config(
                    text=f"● 未找到翻译模型: {model or '（未设置）'}", foreground="red")
                return
            proc = self.translate_server_proc
            if proc is not None and proc.poll() is None and self.translate_server_port:
                url = f"http://127.0.0.1:{self.translate_server_port}/v1"
                if check_server_running(url):
                    self.server_status.config(
                        text=f"● 本地翻译服务在线（端口 {self.translate_server_port}）",
                        foreground="green")
                else:
                    self.server_status.config(
                        text="● 本地翻译服务无响应", foreground="#c0392b")
            else:
                self.server_status.config(
                    text="● 本地配置就绪（翻译时自动启动服务并分配空闲端口，无需设置端口）",
                    foreground="green")
            return
        url = self.remote_api_url.get().rstrip("/")
        api_key = self.remote_api_key.get().strip()
        if check_server_running(url, api_key):
            self.server_status.config(text="● 翻译服务器在线", foreground="green")
        else:
            self.server_status.config(text="● 翻译服务器离线", foreground="red")

    # ---------------- 日志 / 队列 ----------------
    def _log(self, msg: str):
        self.log_queue.put(msg)

    def _poll_queues(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.configure(state="normal")
                timestamp = time.strftime("%H:%M:%S")
                self.log_text.insert("end", f"[{timestamp}] {msg}\n")
                line_count = int(self.log_text.index('end-1c').split('.')[0])
                if line_count > 500:
                    self.log_text.delete("1.0", "100.end")
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        try:
            while True:
                fn = self.ui_queue.get_nowait()
                fn()
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queues)

    def _update_progress(self, pct, text=""):
        pct = max(0, min(100, int(pct)))
        def _do():
            self.progress["value"] = pct
            self.progress_pct.set(f"{pct}%")
            if text:
                self.progress_var.set(text)
        self.ui_queue.put(_do)

    # ---------------- 运行 ----------------
    def _on_run(self):
        """底部「开始」按钮：根据当前标签页分派到转写 / 翻译 / 实时翻译 / 声音克隆"""
        if self.running:
            return
        idx = self.notebook.index("current")
        if idx == self.TAB_CLONE:
            self._on_clone_run()
        elif idx == self.TAB_LIVE:
            self._on_live_run()
        elif idx == self.TAB_TRANS:
            self._on_translate_run()
        else:
            self._on_asr_run()

    def _on_tab_changed(self, event=None):
        """切换标签页时，更新底部按钮文案（运行中保持禁用，不响应）"""
        if self.running:
            return
        idx = self.notebook.index("current")
        if idx == self.TAB_CLONE:
            self.run_btn.config(text="开始合成")
        elif idx == self.TAB_LIVE:
            self.run_btn.config(text="开始实时翻译")
            if not self._live_mics_loaded:
                self._live_mics_loaded = True
                self._refresh_live_mics()
        elif idx == self.TAB_TRANS:
            self.run_btn.config(text="开始翻译")
        else:
            self.run_btn.config(text="开始处理")

    def _on_asr_run(self):
        if self.running:
            return
        exe = self._exe_path()
        if not os.path.isfile(exe):
            messagebox.showerror(
                "错误", f"未找到 crispasr.exe：\n{exe}\n\n"
                         "请点击「程序与模型设置」中的「导入」选择 crispasr.exe")
            return
        model = self.model_var.get()
        if not self.task_files:
            messagebox.showwarning("提示", "请先添加媒体文件到任务列表")
            return
        has_media = any(os.path.splitext(f)[1].lower() in MEDIA_EXTS
                        for f in self.task_files)
        if has_media and not model:
            messagebox.showerror("错误", "请先选择 ASR 模型（可点击「模型管理」下载或导入模型）")
            return
        if has_media:
            if not self._require_ffmpeg("预处理音频/视频"):
                return
            # 外部导入的模型文件可能已被移动/删除，运行前先校验
            if not self._check_model_file(model, "ASR 模型"):
                return
            if self.use_aligner_var.get() and self.aligner_var.get() \
                    and not self._check_model_file(self.aligner_var.get(), "对齐器"):
                return
            vad_model = self.vad_model_var.get()
            if self.use_vad_var.get() and vad_model in self.vad_models \
                    and not self._check_model_file(vad_model, "VAD 模型"):
                return
        for f in self.task_files:
            if not os.path.isfile(f):
                messagebox.showwarning("提示", f"文件不存在: {f}")
                return
            if os.path.splitext(f)[1].lower() not in MEDIA_EXTS | {".srt"}:
                messagebox.showwarning("提示", f"不支持的文件: {f}")
                return
        srt_only = all(os.path.splitext(f)[1].lower() == ".srt"
                       for f in self.task_files)
        if srt_only and not self.translate_enabled_var.get():
            messagebox.showwarning(
                "提示", "任务列表只有 SRT 字幕：请勾选「转写完成后自动翻译字幕」，"
                        "或改用「字幕翻译」选项卡")
            return

        # 翻译参数校验（转写后的自动翻译）
        if self.translate_enabled_var.get() and not self._check_translate_params():
            return

        self._save_config()
        self.running = True
        self.stop_flag = False
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress["value"] = 0
        self.progress_pct.set("0%")
        self.progress_var.set("处理中...")

        files = list(self.task_files)
        threading.Thread(target=self._do_process, args=(files, model), daemon=True).start()

    # ---------------- 字幕翻译运行 ----------------
    def _check_translate_params(self) -> bool:
        """校验翻译引擎参数（本地 crispasr 翻译服务 / 远程 API）"""
        if self.translate_mode_var.get() == "local":
            exe = self._exe_path()
            if not os.path.isfile(exe):
                messagebox.showerror(
                    "错误", f"未找到 crispasr.exe：\n{exe}\n\n"
                             "请点击「字幕转写」页「程序与模型设置」中的「导入」选择 crispasr.exe")
                return False
            model_path = self.local_translate_model.get().strip()
            if not model_path:
                messagebox.showwarning("提示", "请设置本地翻译模型路径（GGUF）")
                return False
            if not os.path.isfile(model_path):
                messagebox.showerror("错误", f"翻译模型文件不存在：\n{model_path}")
                return False
        else:
            if not self.remote_api_url.get().strip():
                messagebox.showwarning("提示", "请设置远程 API 地址")
                return False
            if not self.remote_model_name.get().strip():
                messagebox.showwarning("提示", "请设置远程模型名称")
                return False
        return True

    def _on_translate_run(self):
        """「字幕翻译」页：批量翻译任务列表中的 SRT 字幕（另存为 .zh.srt）"""
        if self.running:
            return
        if not self.trans_files:
            messagebox.showwarning("提示", "请先添加 SRT 字幕文件到任务列表")
            return
        for f in self.trans_files:
            if not os.path.isfile(f):
                messagebox.showwarning("提示", f"文件不存在: {f}")
                return
            if os.path.splitext(f)[1].lower() != ".srt":
                messagebox.showwarning("提示", f"不是 SRT 字幕文件: {f}")
                return
        if not self._check_translate_params():
            return

        self._save_config()
        self.running = True
        self.stop_flag = False
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress["value"] = 0
        self.progress_pct.set("0%")
        self.progress_var.set("翻译中...")

        threading.Thread(target=self._do_translate, args=(list(self.trans_files),),
                         daemon=True).start()

    def _do_translate(self, files):
        total_files = len(files)
        t_start = time.time()

        for file_idx, srt_path in enumerate(files):
            if self.stop_flag:
                self._log(f"用户中断，跳过剩余 {total_files - file_idx} 个文件")
                break
            self._log(f"═══ 任务 {file_idx + 1}/{total_files}: {os.path.basename(srt_path)} ═══")
            self._update_progress(int(file_idx / total_files * 100),
                                  f"翻译 {file_idx + 1}/{total_files}")
            try:
                self._translate_srt(srt_path, file_idx, total_files)
            except Exception as e:
                self._log(f"❌ 文件翻译出错: {e}")
                import traceback
                self._log(traceback.format_exc())

        elapsed = time.time() - t_start
        if self.stop_flag:
            self._update_progress(100, f"已停止 ({total_files} 个文件)")
            self._log(f"═══ 已停止: 总耗时 {elapsed:.1f}s ({elapsed/60:.1f}min) ═══")
        else:
            self._update_progress(100, f"全部完成 ({total_files} 个文件)")
            self._log(f"═══ 全部任务完成: {total_files} 个文件，总耗时 {elapsed:.1f}s ({elapsed/60:.1f}min) ═══")

        self._stop_translate_server()
        self.running = False
        self.stop_flag = False
        self.ui_queue.put(self._on_finish_ui)

    # ---------------- 实时翻译运行（两段式管线） ----------------
    def _live_lang_code(self) -> str:
        label = self.live_lang_var.get()
        for l, code in LANGUAGES:
            if l == label:
                return code
        return "auto"

    def _live_source_lang_name(self) -> str:
        """实时翻译源语言全称（Hy-MT3 用）；识别语言为自动检测时返回空串"""
        label = self.live_lang_var.get()
        for l, code in LANGUAGES:
            if l == label:
                return "" if code == "auto" else l
        return ""

    def _rt_ui(self, fn):
        """把实时预览更新排到主线程执行（worker → ui_queue）"""
        self.ui_queue.put(fn)

    def _rt_set_state_async(self, session, state, color="gray"):
        self._rt_ui(lambda: self._rt_set_state(session, state, color))

    def _on_live_clear(self):
        if self.running:
            return
        self._rt_clear_preview()
        self._rt_set_state(self._rt_session, "未开始", "gray")
        self._log("已清空实时预览")

    def _rt_clear_preview(self):
        for widget in (self.rt_src_text, self.rt_dst_text):
            widget.configure(state="normal")
            widget.delete("1.0", "end")
            widget.configure(state="disabled")
        self._rt_next_row = 1
        self._rt_final_count = 0
        self._rt_trans_count = 0

    def _rt_refresh_status(self):
        if self._rt_state == "监听中":
            text = (f"● 监听中 · 已识别 {self._rt_final_count} 句 · "
                    f"已翻译 {self._rt_trans_count} 句")
        else:
            text = f"● {self._rt_state}" if self._rt_state else "● 未开始"
        self.rt_status_lbl.config(text=text, foreground=self._rt_state_color)

    def _rt_set_state(self, session, state, color="gray"):
        if session != self._rt_session:
            return
        self._rt_state = state
        self._rt_state_color = color
        self._rt_refresh_status()

    @staticmethod
    def _rt_write_row(widget, row, content, tag=None):
        """写入/覆盖预览行：row 超出当前行数时在末尾追加新行，
        否则只替换该行内容（末行不带尾随换行，避免 Tk 删除时吞掉上一行换行）"""
        widget.configure(state="normal")
        last = int(widget.index("end-1c").split(".")[0])
        if row > last + 1:
            row = last + 1
        if row == last + 1:
            widget.insert("end-1c", "\n" + content)
        else:
            widget.delete(f"{row}.0", f"{row}.end")
            widget.insert(f"{row}.0", content)
        if tag:
            widget.tag_add(tag, f"{row}.0", f"{row}.end")
        widget.configure(state="disabled")
        widget.see("end")

    @classmethod
    def _rt_update_row(cls, widget, row, content, tag=None):
        """替换已存在行的内容（保留行号，供译文回填）"""
        last = int(widget.index("end-1c").split(".")[0])
        if row > last:
            cls._rt_write_row(widget, row, content, tag)
            return
        widget.configure(state="normal")
        widget.delete(f"{row}.0", f"{row}.end")
        widget.insert(f"{row}.0", content)
        if tag:
            widget.tag_add(tag, f"{row}.0", f"{row}.end")
        widget.configure(state="disabled")
        widget.see("end")

    @staticmethod
    def _rt_clean_text(text: str, max_run: int = 2) -> str:
        """实时文字清洗：单行化 + 压缩重复标点 + 丢弃纯标点/空白内容"""
        text = re.sub(r"\s*\n\s*", " ", text or "").strip()
        text = collapse_punct_runs(text, max_run)
        if re.search(r"[ぁ-んァ-ヶ]", text) or _PUNCT_FLOOD_RE.search(text):
            text = _deep_clean_text(text)
        if not has_readable_text(text):
            return ""
        return text.strip()

    def _rt_show_partial(self, session, text):
        if session != self._rt_session:
            return
        self._rt_write_row(self.rt_src_text, self._rt_next_row, text, tag="partial")

    def _rt_drop_partial(self, session):
        if session != self._rt_session:
            return
        self._rt_write_row(self.rt_src_text, self._rt_next_row, "")

    def _rt_add_final(self, session, row, text, ts):
        if session != self._rt_session:
            return
        if row != self._rt_next_row:
            row = self._rt_next_row
        self._rt_write_row(self.rt_src_text, row, f"[{ts}] {text}")
        self._rt_write_row(self.rt_dst_text, row, f"[{ts}] （翻译中…）")
        self._rt_next_row = row + 1
        self._rt_final_count += 1
        self._rt_refresh_status()

    def _rt_finish_translation(self, session, row, ts, translated, failed=False):
        if session != self._rt_session:
            return
        if failed:
            self._rt_update_row(self.rt_dst_text, row, f"[{ts}] （翻译失败）", tag="error")
        else:
            translated = re.sub(r"\s*\n\s*", " ", translated or "").strip()
            self._rt_update_row(self.rt_dst_text, row, f"[{ts}] {translated}")
        self._rt_trans_count += 1
        self._rt_refresh_status()

    def _live_mic_device(self) -> str:
        """当前选中的麦克风设备名（选默认项时返回空串）"""
        sel = self.live_mic_var.get().strip()
        return "" if not sel or sel == LIVE_MIC_DEFAULT else sel

    def _refresh_live_mics(self):
        """后台枚举麦克风设备（ffmpeg dshow），完成后在主线程刷新下拉列表"""
        if not hasattr(self, "live_mic_combo"):
            return
        ffmpeg = self._ffmpeg_path()
        if not ffmpeg:
            self._log("未找到 ffmpeg，无法枚举麦克风（请将 ffmpeg 加入 PATH，"
                      "或在「字幕转写」页「程序与模型设置」中手动选择 ffmpeg.exe）")
            return
        self._log("正在检测麦克风设备...")

        def _work():
            devices = list_microphones(ffmpeg)

            def _apply():
                self.live_mic_devices = devices
                values = [LIVE_MIC_DEFAULT] + list(devices)
                cur = self.live_mic_var.get().strip()
                # 已保存 / 当前选中的设备即使本次未检测到也保留在下拉中
                for extra in (self._live_mic_saved, cur):
                    if extra and extra != LIVE_MIC_DEFAULT and extra not in values:
                        values.append(extra)
                self.live_mic_combo["values"] = values
                if self.live_mic_var.get().strip() not in values:
                    self.live_mic_var.set(LIVE_MIC_DEFAULT)
                if devices:
                    self._log("检测到麦克风: " + "；".join(devices))
                else:
                    self._log("未检测到可用麦克风（仍可使用默认麦克风）")

            self.ui_queue.put(_apply)

        threading.Thread(target=_work, daemon=True).start()

    def _on_live_run(self):
        """「实时翻译」页：启动两段式实时管线（流式 ASR → 固定 Hy-MT3-1.8B 翻译）"""
        if self.running:
            return
        exe = self._exe_path()
        if not os.path.isfile(exe):
            messagebox.showerror(
                "错误", f"未找到 crispasr.exe：\n{exe}\n\n"
                         "请点击「字幕转写」页「程序与模型设置」中的「导入」选择 crispasr.exe")
            return
        model = self.live_asr_model_var.get().strip()
        if not model:
            messagebox.showerror("错误", "请先选择 ASR 模型（可点击「模型管理」下载或导入模型）")
            return
        if not self._check_model_file(model, "ASR 模型"):
            return
        trans_model = find_translate_model(self.extra_models)
        if not trans_model:
            messagebox.showerror(
                "错误", f"未找到固定的实时翻译模型 {TRANSLATE_MODEL_LABEL}。\n\n"
                         f"请将 {TRANSLATE_MODEL_LABEL}*.gguf 放入 models 目录后重试：\n{MODELS_DIR}")
            return
        target_label = self.live_target_lang_var.get()
        target_lang = dict(LIVE_TRANSLATE_TARGETS).get(target_label)
        if not target_lang:
            messagebox.showwarning("提示", "请选择翻译语言（中文 / 英文 / 日文）")
            return

        # 指定麦克风由 GUI 用 ffmpeg dshow 采集，未找到 ffmpeg 时无法采集
        mic_device = self._live_mic_device()
        ffmpeg_path = self._ffmpeg_path()
        if mic_device and not ffmpeg_path:
            messagebox.showerror(
                "错误", "未找到 ffmpeg，无法从指定麦克风采集音频。\n\n"
                         "请将 ffmpeg 加入 PATH，或在「字幕转写」页「程序与模型设置」中"
                         "手动选择 ffmpeg.exe，或改用「默认麦克风（系统默认）」")
            return

        # 实时识别固定开启 VAD 断句：说完一句才会产生 final 事件送入翻译
        # VAD 模型/阈值/切段参数取「实时翻译」页自己的设置（与「字幕转写」页相互独立）
        vad_sel = self.live_vad_model_var.get().strip() or "silero"
        if vad_sel in self.vad_models:
            if not self._check_model_file(vad_sel, "VAD 模型"):
                return
            vad_arg = self._model_path(vad_sel) or os.path.join(MODELS_DIR, vad_sel)
        else:
            vad_arg = vad_sel

        # 在主线程快照全部配置，工作线程内不再访问 Tk 变量
        model_path = self._model_path(model) or os.path.join(MODELS_DIR, model)
        cfg = {
            "exe": exe,
            "model_name": model,
            "model_path": model_path,
            "backend": infer_backend(model),
            "external_model": self._is_external_model(model_path),
            "source_lang_code": self._live_lang_code(),
            "source_lang_name": self._live_source_lang_name(),
            "mic_device": mic_device,
            "ffmpeg": ffmpeg_path,
            "target_lang": target_lang,
            "translate_model_path": trans_model,
            "gpu_layers": _var_int(self.local_translate_gpu_layers, -1),
            "threads": str(self.threads_var.get() or "4"),
            "device": self.device_var.get(),
            "vad_model_arg": vad_arg,
            "vad_threshold": self.live_vad_thresh_var.get().strip(),
            "vad_min_speech_ms": _var_int(self.live_vad_min_speech_ms, 250),
            "vad_min_silence_ms": _var_int(self.live_vad_min_silence_ms, 150),
            "vad_speech_pad_ms": _var_int(self.live_vad_speech_pad_ms, 30),
            "vad_max_speech_s": _var_float(self.live_vad_max_speech_s, 12.0),
            "punct_max_run": max(1, _var_int(self.asr_max_punct_run, 2)),
        }

        self._save_config()
        self.running = True
        self.stop_flag = False
        self._rt_session += 1
        session = self._rt_session
        self._rt_clear_preview()
        self._rt_state = "启动中…"
        self._rt_state_color = "#b8860b"
        self._rt_refresh_status()
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.rt_clear_btn.config(state="disabled")
        self.progress["mode"] = "indeterminate"
        self.progress.start(12)
        self.progress_pct.set("--")
        self.progress_var.set("实时监听中...")
        self._log("═══ 实时翻译：两段式管线（流式 ASR → Hy-MT3-1.8B）═══")
        self._log(f"第 1 段 ASR: {model}（后端 {cfg['backend']}，语言 {self.live_lang_var.get()}）")
        self._log(f"VAD: {os.path.basename(vad_arg) or vad_arg}（阈值 {cfg['vad_threshold']}，"
                  f"最短语音 {cfg['vad_min_speech_ms']}ms，静音切段 {cfg['vad_min_silence_ms']}ms，"
                  f"补边 {cfg['vad_speech_pad_ms']}ms，最长 {cfg['vad_max_speech_s']}s）")
        self._log(f"麦克风: {mic_device or '系统默认'}")
        self._log(f"第 2 段 翻译: {trans_model} → {target_label}")
        threading.Thread(target=self._do_live_translate, args=(session, cfg),
                         daemon=True).start()

    def _do_live_translate(self, session, cfg):
        """实时翻译工作线程：crispasr 麦克风流式 ASR → 队列 → Hy-MT3-1.8B 翻译"""
        asr_proc = None
        trans_proc = None
        capture_proc = None
        trans_q = queue.Queue()
        trans_thread = None
        t_start = time.time()
        try:
            # ---- 启动 crispasr 翻译服务（固定模型 Hy-MT3-1.8B） ----
            self._rt_set_state_async(session, "启动翻译模型 Hy-MT3-1.8B …", "#b8860b")
            port = find_free_port()
            base_url = f"http://127.0.0.1:{port}/v1"
            self._log(f"正在启动实时翻译服务（{TRANSLATE_MODEL_LABEL}，端口 {port}）...")
            try:
                trans_proc = start_crispasr_chat_server(
                    cfg["exe"], cfg["translate_model_path"], port,
                    gpu_layers=cfg["gpu_layers"], on_log=self._log)
            except Exception as e:
                self._log(f"❌ 启动实时翻译模型失败: {e}")
                self._rt_set_state_async(session, "启动失败（翻译模型）", "#c0392b")
                return
            self.live_translate_proc = trans_proc
            if self.stop_flag:
                return

            # ---- 第 2 段：翻译线程（顺序消费 final 句队列，携带上文背景） ----
            def translator_worker():
                history = []        # [(原文, 译文)] 最近若干句，作为上下文背景
                while True:
                    job = trans_q.get()
                    if job is None or self.stop_flag:
                        break
                    row, text, ts = job
                    bg_blocks = []
                    if history:
                        bg_blocks.append("[上文·原文]\n" + "\n".join(o for o, _ in history))
                        bg_blocks.append("[上文·译文]\n" + "\n".join(t or o for o, t in history))
                    background = "\n".join(bg_blocks)
                    try:
                        out = translate_text(
                            text, base_url, "local", "not-needed",
                            background_text=background,
                            target_lang=cfg["target_lang"],
                            max_retries=2,
                            source_lang=cfg["source_lang_name"],
                            sampling=TRANSLATE_SAMPLING_LOCAL)
                    except Exception as e:
                        self._log(f"⚠ 实时翻译失败: {text}（{e}）")
                        self._rt_ui(lambda s=session, r=row, t=ts:
                                    self._rt_finish_translation(s, r, t, "", failed=True))
                        continue
                    history.append((text, out))
                    if len(history) > LIVE_TRANSLATE_CONTEXT:
                        history = history[-LIVE_TRANSLATE_CONTEXT:]
                    self._log(f"[实时翻译] {text} → {out}")
                    self._rt_ui(lambda s=session, r=row, t=ts, o=out:
                                self._rt_finish_translation(s, r, t, o))

            trans_thread = threading.Thread(target=translator_worker, daemon=True)
            trans_thread.start()

            # ---- 第 1 段：crispasr 流式识别（JSON-Lines 事件） ----
            # 默认麦克风：crispasr --live 自行采集；指定麦克风：crispasr --live 只能打开系统默认
            # 麦克风，因此由 GUI 起 ffmpeg dshow 采集 16kHz/单声道 PCM，经 stdin 喂给 crispasr --stream
            mic_device = cfg.get("mic_device", "")
            cmd = [cfg["exe"], "--stream" if mic_device else "--live",
                   "--vad", "-vm", cfg["vad_model_arg"],
                   "--stream-json", "--stream-realtime"]
            if cfg["backend"] != "whisper":
                cmd += ["--backend", cfg["backend"]]
            cmd += ["-m", cfg["model_path"]]
            if cfg["external_model"]:
                cmd += ["--cache-dir", MODELS_DIR]
            cmd += ["-l", cfg["source_lang_code"], "-t", cfg["threads"]]
            # VAD 细分参数：使用「实时翻译」页的 VAD 断句设置
            thr = cfg.get("vad_threshold") or ""
            try:
                float(thr)
                if thr:
                    cmd += ["-vt", thr]
            except ValueError:
                pass
            if cfg["vad_min_speech_ms"] > 0:
                cmd += ["-vspd", str(cfg["vad_min_speech_ms"])]
            if cfg["vad_min_silence_ms"] > 0:
                cmd += ["-vsd", str(cfg["vad_min_silence_ms"])]
            if cfg["vad_speech_pad_ms"] > 0:
                cmd += ["-vp", str(cfg["vad_speech_pad_ms"])]
            if cfg["vad_max_speech_s"] > 0:
                cmd += ["-vmsd", str(cfg["vad_max_speech_s"])]
            dev = cfg["device"]
            if dev.startswith("GPU"):
                cmd += ["--gpu-backend", "vulkan"]
            elif dev.startswith("CPU"):
                cmd += ["-ng"]

            ffmpeg = cfg.get("ffmpeg", "") if mic_device else None
            if mic_device and not ffmpeg:
                raise RuntimeError(
                    "未找到 ffmpeg，无法从指定麦克风采集音频（请将 ffmpeg 加入 PATH，"
                    "或在「字幕转写」页「程序与模型设置」中手动选择 ffmpeg.exe）")
            self._log("命令: " + subprocess.list2cmdline(cmd))
            asr_proc = subprocess.Popen(
                cmd, cwd=APP_DIR,
                stdin=subprocess.PIPE if mic_device else None,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW)
            self.process = asr_proc

            if mic_device:
                # ffmpeg 采集指定麦克风（dshow）→ 16kHz/单声道/s16le PCM → crispasr stdin
                cap_cmd = [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-f", "dshow", "-i", f"audio={mic_device}",
                    "-f", "s16le", "-ar", "16000", "-ac", "1", "-",
                ]
                self._log("采集命令: " + subprocess.list2cmdline(cap_cmd))
                capture_proc = subprocess.Popen(
                    cap_cmd, cwd=APP_DIR, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                self.live_capture_proc = capture_proc

                def drain_capture_stderr(cap):
                    try:
                        for line in iter(cap.stderr.readline, b""):
                            line = line.decode("utf-8", errors="replace").rstrip()
                            if line:
                                self._log(f"[麦克风] {line}")
                    except Exception:
                        pass

                def pump_capture(cap, asr):
                    # 把 ffmpeg 输出的 PCM 原样转发到 crispasr stdin；采集结束则关闭 stdin 触发收尾
                    try:
                        while True:
                            chunk = cap.stdout.read1(4096)
                            if not chunk:
                                break
                            asr.stdin.buffer.write(chunk)
                            asr.stdin.buffer.flush()
                    except Exception:
                        pass
                    finally:
                        try:
                            asr.stdin.close()
                        except Exception:
                            pass

                threading.Thread(target=drain_capture_stderr, args=(capture_proc,),
                                 daemon=True).start()
                threading.Thread(target=pump_capture, args=(capture_proc, asr_proc),
                                 daemon=True).start()

            # stderr 单独守护线程消费（过滤 VAD 模型加载刷屏），防止管道写满阻塞
            def drain_stderr(proc):
                try:
                    for line in iter(proc.stderr.readline, ""):
                        line = line.rstrip()
                        if not line or line.startswith("whisper_vad_"):
                            continue
                        self._log(f"[ASR] {line}")
                except Exception:
                    pass

            threading.Thread(target=drain_stderr, args=(asr_proc,), daemon=True).start()
            self._rt_set_state_async(session, "监听中", "green")

            next_row = 1
            last_partial = ""
            last_final = ""
            for raw in asr_proc.stdout:
                if self.stop_flag:
                    break
                raw = raw.strip()
                if not raw:
                    continue
                if not raw.startswith("{"):
                    self._log(f"[ASR] {raw}")
                    continue
                try:
                    evt = json.loads(raw)
                except Exception:
                    self._log(f"[ASR] {raw}")
                    continue
                etype = evt.get("type")
                if etype == "partial":
                    text = self._rt_clean_text(evt.get("text", ""), cfg["punct_max_run"])
                    if text and text != last_partial:
                        last_partial = text
                        self._rt_ui(lambda s=session, t=text: self._rt_show_partial(s, t))
                elif etype == "final":
                    last_partial = ""
                    text = self._rt_clean_text(evt.get("text", ""), cfg["punct_max_run"])
                    if not text or text == last_final:
                        # 纯标点/空白或与上一句完全相同的重复输出：丢弃并清掉临时行
                        self._rt_ui(lambda s=session: self._rt_drop_partial(s))
                        continue
                    last_final = text
                    row = next_row
                    next_row += 1
                    ts = time.strftime("%H:%M:%S")
                    self._rt_ui(lambda s=session, r=row, t=text, tss=ts:
                                self._rt_add_final(s, r, t, tss))
                    trans_q.put((row, text, ts))
                # silence 事件仅表示当前静音，无需处理

            try:
                rc = asr_proc.wait(timeout=5)
            except Exception:
                rc = -1
            if self.stop_flag:
                self._log("⏹ 实时翻译已停止")
            else:
                self._log(f"实时识别进程已退出（退出码 {rc}）")
            if (capture_proc is not None and capture_proc.poll() is not None
                    and not self.stop_flag):
                self._log(f"麦克风采集进程已退出（退出码 {capture_proc.returncode}）")
        except Exception as e:
            self._log(f"❌ 实时翻译出错: {e}")
            import traceback
            self._log(traceback.format_exc())
        finally:
            trans_q.put(None)
            if capture_proc is not None:
                if capture_proc.poll() is None:
                    try:
                        capture_proc.terminate()
                        try:
                            capture_proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            capture_proc.kill()
                    except Exception:
                        pass
                for _pipe in (capture_proc.stdout, capture_proc.stderr):
                    try:
                        _pipe.close()
                    except Exception:
                        pass
                if self.live_capture_proc is capture_proc:
                    self.live_capture_proc = None
            if asr_proc is not None and asr_proc.poll() is None:
                try:
                    asr_proc.terminate()
                    try:
                        asr_proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        asr_proc.kill()
                except Exception:
                    pass
            if asr_proc is not None and asr_proc.stdin is not None:
                try:
                    asr_proc.stdin.close()
                except Exception:
                    pass
            if self.process is asr_proc:
                self.process = None
            # 先等翻译线程把队列里剩余句子翻完，再停翻译服务
            if trans_thread is not None:
                if self.stop_flag:
                    trans_thread.join(timeout=1.0)
                else:
                    # 正常结束：等剩余句子翻译完（最长 30s，取消可提前打断）
                    deadline = time.time() + 30.0
                    while (trans_thread.is_alive() and not self.stop_flag
                           and time.time() < deadline):
                        trans_thread.join(timeout=0.2)
                    trans_thread.join(timeout=1.0)
            if trans_proc is not None:
                stop_translate_server(trans_proc, self._log)
                if self.live_translate_proc is trans_proc:
                    self.live_translate_proc = None
            elapsed = time.time() - t_start
            self._log(f"═══ 实时翻译结束（本次耗时 {elapsed:.1f}s）═══")

            def _finish():
                self._rt_set_state(session, "已停止", "gray")
                self._rt_session += 1      # 使旧会话的迟到回调失效

            self._rt_ui(_finish)
            self.running = False
            self.stop_flag = False
            self.ui_queue.put(self._on_finish_ui)

    # ---------------- 声音克隆运行 ----------------
    def _on_clone_run(self):
        if self.running:
            return
        exe = self._exe_path()
        if not os.path.isfile(exe):
            messagebox.showerror(
                "错误", f"未找到 crispasr.exe：\n{exe}\n\n"
                         "请点击「程序与模型设置」中的「导入」选择 crispasr.exe")
            return
        voice = self.clone_voice_path.get().strip()
        if not voice:
            messagebox.showwarning("提示", "请先选择参考音频文件（WAV/MP3/FLAC 等）")
            return
        if not os.path.isfile(voice):
            messagebox.showerror("错误", f"参考音频文件不存在：\n{voice}")
            return
        if not self._require_ffmpeg("预处理参考音频"):
            return
        text = self.clone_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("提示", "请输入要合成的文本")
            return
        if not self.clone_consent_var.get():
            messagebox.showwarning("提示", "请勾选确认拥有该参考声音的克隆授权")
            return
        # qwen3-tts 用 --voice 指向 WAV 时 ref-text 必填（不能自动转写）
        backend = self.clone_backend_var.get()
        if backend.startswith("qwen3-tts") and not self.clone_ref_text_var.get().strip():
            messagebox.showwarning("提示", "qwen3-tts 声音克隆必须提供「参考文本」（参考音频的原文）")
            return
        if self.clone_model_var.get() not in ("", "auto") \
                and not self._check_model_file(self.clone_model_var.get(), "声音克隆模型"):
            return
        out = self.clone_output_path.get().strip()
        if not out:
            out = os.path.join(APP_DIR, "tts_output.wav")
            self.clone_output_path.set(out)

        self._save_config()
        self.running = True
        self.stop_flag = False
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress["value"] = 0
        self.progress_pct.set("0%")
        self.progress_var.set("合成中...")

        threading.Thread(target=self._do_clone, args=(voice, text, out), daemon=True).start()

    def _do_clone(self, voice, text, out):
        t_start = time.time()
        self._log(f"═══ 声音克隆 ({self.clone_backend_var.get()}) ═══")
        self._log(f"参考音频: {voice}")
        self._log(f"输出文件: {out}")
        try:
            ok = self._run_clone(voice, text, out)
            if ok:
                self._log(f"✅ 合成完成: {out}（耗时 {time.time() - t_start:.1f}s）")
                self.ui_queue.put(lambda: messagebox.showinfo("完成", f"音频已保存：\n{out}"))
            else:
                self._log("❌ 合成未完成，请检查日志")
        except Exception as e:
            self._log(f"❌ 合成出错: {e}")
            import traceback
            self._log(traceback.format_exc())
        finally:
            self._cleanup_tmp()
            self.running = False
            self.stop_flag = False
            self.ui_queue.put(self._on_finish_ui)

    def _run_clone(self, voice, text, out) -> bool:
        backend = self.clone_backend_var.get()
        # 参考音频必须用 ffmpeg 预处理为 24kHz/单声道/16-bit WAV
        # （qwen3_tts 要求 voice prompt 为 24kHz，否则合成失败）
        self._log("用 ffmpeg 预处理参考音频（24kHz 单声道）...")
        voice_norm = self._preprocess_audio(voice, sr=24000)
        if not voice_norm:
            self._log("❌ 参考音频预处理失败")
            return False
        voice_for_cmd = voice_norm

        cmd = [self._exe_path(), "--backend", backend]
        m = self.clone_model_var.get()
        if m == "auto":
            cmd += ["-m", "auto"]
        else:
            model_path = self._model_path(m) or os.path.join(MODELS_DIR, m)
            cmd += ["-m", model_path]
            # 模型在 models 目录之外时，tokenizer 等伴随模型仍到 models 目录查找
            if self._is_external_model(model_path):
                cmd += ["--cache-dir", MODELS_DIR]
        cmd += ["--voice", voice_for_cmd]
        ref_text = self.clone_ref_text_var.get().strip()
        if ref_text:
            cmd += ["--ref-text", ref_text]
        cmd += ["--i-have-rights"]
        tl = clone_lang_code(self.clone_target_lang_var.get())
        if tl:
            cmd += ["-tl", tl]
        sl = clone_lang_code(self.clone_source_lang_var.get())
        if sl:
            cmd += ["-sl", sl]
        cmd += ["--tts", text]
        cmd += ["--tts-output", out]

        # GPU 策略：qwen3-tts 在 Vulkan 下必然误算/失控产出乱音（#304/#337），
        # 官方修复即自动改走 CPU；CRISPASR_*_VULKAN_NATIVE=1 只是 A/B 测试开关，非加速。
        # 故强制 --no-gpu。
        cmd += ["--no-gpu"]
        self._log("固定使用 CPU 合成（qwen3-tts 在 Vulkan 下会产出乱音，#304/#337）")

        self._log("命令: " + subprocess.list2cmdline(cmd))
        self.process = subprocess.Popen(
            cmd, cwd=APP_DIR,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW)

        for line in self.process.stdout:
            if self.stop_flag:
                break
            line = line.rstrip("\n")
            if line.strip():
                self._log(line)

        self.process.wait()
        self.process = None

        if self.stop_flag:
            self._log("⚠ 已手动停止")
            return False
        if os.path.isfile(out):
            return True
        self._log("❌ 未生成输出音频")
        return False

    def _do_process(self, files, model):
        total_files = len(files)
        t_start = time.time()

        for file_idx, input_path in enumerate(files):
            if self.stop_flag:
                self._log(f"用户中断，跳过剩余 {total_files - file_idx} 个文件")
                break
            self._log(f"═══ 任务 {file_idx + 1}/{total_files}: {os.path.basename(input_path)} ═══")
            self._update_progress(int(file_idx / total_files * 100),
                                  f"处理 {file_idx + 1}/{total_files}")
            try:
                self._process_one(input_path, model, file_idx, total_files)
            except Exception as e:
                self._log(f"❌ 文件处理出错: {e}")
                import traceback
                self._log(traceback.format_exc())

        elapsed = time.time() - t_start
        if self.stop_flag:
            self._update_progress(100, f"已停止 ({total_files} 个文件)")
            self._log(f"═══ 已停止: 总耗时 {elapsed:.1f}s ({elapsed/60:.1f}min) ═══")
        else:
            self._update_progress(100, f"全部完成 ({total_files} 个文件)")
            self._log(f"═══ 全部任务完成: {total_files} 个文件，总耗时 {elapsed:.1f}s ({elapsed/60:.1f}min) ═══")

        self._cleanup_tmp()
        self._stop_translate_server()
        self.running = False
        self.stop_flag = False
        self.ui_queue.put(self._on_finish_ui)

    def _process_one(self, input_path: str, model: str, file_idx: int, total_files: int):
        """处理单个任务文件：媒体→识别→srt→（可选）翻译；.srt→仅翻译"""
        if os.path.splitext(input_path)[1].lower() == ".srt":
            # SRT 任务：跳过识别，直接翻译
            self._translate_srt(input_path, file_idx, total_files)
            return

        base = os.path.splitext(input_path)[0]
        srt_path = base + ".srt"

        # 单文件进度分配：开启翻译时识别与翻译各占 50%，不翻译时识别占 100%
        translate_on = self.translate_enabled_var.get()
        asr_span = 0.5 if translate_on else 1.0

        # ---- 阶段 1: 识别 ----
        self._log("═══ 阶段 1/2: 字幕识别 ═══")
        target = input_path
        ext = os.path.splitext(input_path)[1].lower()
        if ext in VIDEO_EXTS or ext in AUDIO_EXTS:
            self._update_progress(int(file_idx / total_files * 100),
                                  f"预处理 {file_idx + 1}/{total_files}")
            # 用 ffmpeg 统一预处理为 16kHz/单声道/16-bit WAV（不分割，整段识别）
            self._log("用 ffmpeg 预处理音频（16kHz 单声道，不分割）...")
            # align_to_container=True：自动校正音轨时间戳错标导致的时间轴漂移
            target = self._preprocess_audio(input_path, align_to_container=True)
            if not target:
                self._log("❌ 音频预处理失败")
                return

        ok = self._run_crispasr(target, srt_path, model, file_idx, total_files, asr_span)
        if not ok:
            self._log("❌ 识别失败，跳过翻译")
            return
        self._log(f"字幕已保存: {srt_path}")
        # 识别阶段收尾：进度推进到该文件识别阶段末尾
        self._update_progress(int((file_idx + asr_span) / total_files * 100),
                              f"转写完成 {file_idx + 1}/{total_files}")

        # ---- 阶段 2: 翻译 ----
        if not translate_on:
            self._log("已跳过翻译（未启用）")
            return

        self._log("═══ 阶段 2/2: 翻译字幕 ═══")
        self._translate_srt(srt_path, file_idx, total_files, base_off=asr_span)

    def _translate_srt(self, srt_path: str, file_idx: int, total_files: int,
                       base_off: float = 0.0):
        """翻译单个 SRT：读取 → 翻译 → 保存 <base>.zh.srt。
        base_off 为该文件进度中翻译阶段的起始占比（转写+翻译流程 0.5，仅翻译 0）。"""
        base = os.path.splitext(srt_path)[0]
        zh_path = base + ".zh.srt"
        if os.path.abspath(zh_path) == os.path.abspath(srt_path):
            self._log(f"⚠ 跳过: 输出路径与输入相同（{os.path.basename(srt_path)} 已是翻译版？）")
            return

        subtitles = parse_srt(srt_path)
        if self.asr_clean_punct.get() and subtitles:
            fix_negative_timestamps(subtitles)
            cleaned, dropped = clean_punct_garbage(
                subtitles, int(self.asr_max_punct_run.get() or 2))
            if dropped:
                self._log(f"🧹 已跳过 {dropped} 条纯标点/空白/喘息字幕")
                subtitles = cleaned
        if not subtitles:
            self._log("没有可翻译的字幕")
            return
        self._log(f"共 {len(subtitles)} 条字幕，开始翻译...")
        self._update_progress(int((file_idx + base_off) / total_files * 100),
                              f"翻译 {file_idx + 1}/{total_files}")

        is_local = self.translate_mode_var.get() == "local"
        if is_local:
            model_name = "local"
            api_key = "not-needed"
            # 批量翻译时复用同一个 crispasr 翻译服务进程，避免每个文件都重新加载模型；
            # 进程由调用方（_do_process / _do_translate）在整批任务结束后统一停止
            if not self._ensure_translate_server():
                return
            base_url = f"http://127.0.0.1:{self.translate_server_port}/v1"
        else:
            base_url = self.remote_api_url.get().rstrip("/")
            model_name = self.remote_model_name.get().strip()
            api_key = self.remote_api_key.get().strip() or "not-needed"

        def on_trans_progress(done, total):
            pct = int((file_idx + base_off + (done / total) * (1.0 - base_off))
                      / total_files * 100)
            self._update_progress(pct, f"翻译 {file_idx + 1}/{total_files}: {done}/{total}")

        result = translate_subtitles(
            subtitles, model_name, base_url, api_key,
            target_lang=self.target_lang.get(),
            context_size=self.context_size.get(),
            batch_size=self.translate_batch_size.get(),
            delay=self.translate_delay.get(),
            on_progress=on_trans_progress,
            on_log=self._log,
            check_stop=lambda: self.stop_flag,
            prompt_template=self._prompt_template(),
            source_lang=self._resolve_source_lang(),
            sampling=(TRANSLATE_SAMPLING_LOCAL if is_local
                      else TRANSLATE_SAMPLING_REMOTE),
            context_use_translated=self.context_use_translated.get())

        if result["stopped"]:
            self._log(f"⏹ 已停止: 不保存未完成的译文（共 {len(subtitles)} 条，重新运行将从头翻译）")
            return
        if result["failed"]:
            self._log(f"⚠ 有 {len(result['failed'])} 条翻译失败，已保留原文，请检查上方日志")
        if len(result["failed"]) == len(subtitles):
            self._log("❌ 全部条目翻译失败，未生成 .zh.srt")
            return
        write_srt(result["subtitles"], zh_path)
        self._log(f"翻译字幕已保存: {zh_path}")

    def _run_crispasr(self, target: str, srt_path: str, model: str,
                      file_idx: int = 0, total_files: int = 1, span: float = 1.0) -> bool:
        """运行 crispasr 生成 srt，返回是否成功。
        span 为该文件进度中识别阶段的占比（开启翻译时 0.5，否则 1.0）；
        -pp 会在识别过程中输出「progress =  N%」，据此把识别进度映射到进度条。"""
        cmd = [self._exe_path()]
        # 后端由模型文件名自动推断（GUI 不再提供手动选择）
        if infer_backend(model) != "whisper":
            cmd += ["--backend", infer_backend(model)]

        model_path = self._model_path(model) or os.path.join(MODELS_DIR, model)
        if not os.path.isfile(model_path):
            self._log(f"❌ 模型文件不存在: {model_path}")
            return False
        cmd += ["-m", model_path]
        # 模型在 models 目录之外时，伴随模型（对齐器 / tokenizer 等）仍到 models 目录查找
        if self._is_external_model(model_path):
            cmd += ["--cache-dir", MODELS_DIR]

        if self.use_aligner_var.get() and self.aligner_var.get():
            cmd += ["-am", self._model_path(self.aligner_var.get())
                    or os.path.join(MODELS_DIR, self.aligner_var.get())]

        cmd += ["-f", target]
        cmd += ["-l", self._lang_code()]
        cmd += ["-t", str(self.threads_var.get() or "4")]

        if self.use_vad_var.get():
            cmd += ["--vad"]
            vad_model = self.vad_model_var.get()
            if vad_model in self.vad_models:
                cmd += ["-vm", self._model_path(vad_model)
                        or os.path.join(MODELS_DIR, vad_model)]
            elif vad_model and vad_model != "auto":
                cmd += ["-vm", vad_model]
            thr = self.vad_thresh_var.get().strip()
            if thr:
                try:
                    float(thr)
                    cmd += ["-vt", thr]
                except ValueError:
                    pass
            # VAD 细分参数：丢弃过短的碎片段 / 静音才切段 / 语音段前后补边
            for flag, var in (("-vspd", self.asr_vad_min_speech_ms),
                              ("-vsd", self.asr_vad_min_silence_ms),
                              ("-vp", self.asr_vad_speech_pad_ms)):
                try:
                    val = int(var.get() or 0)
                except (TypeError, ValueError):
                    continue
                if val > 0:
                    cmd += [flag, str(val)]
            # 语音段时长硬上限：超过即强制切开（对话无停顿时防止整段过长）
            try:
                max_speech = float(self.asr_vad_max_speech_s.get() or 0)
            except (TypeError, ValueError):
                max_speech = 0
            if max_speech > 0:
                cmd += ["-vmsd", str(max_speech)]

        # ---- 防幻觉参数：抑制「整段标点」这类无意义输出 ----
        if self.asr_no_fallback.get():
            # 解码失败时不再回退到温度采样（回退会产生随机乱码/标点串）
            cmd += ["-nf"]
        # 单条字幕最大字符数：段内按 token/词再切分（0=不限制）
        try:
            max_len = int(self.asr_max_segment_len.get() or 0)
        except (TypeError, ValueError):
            max_len = 0
        if max_len > 0:
            cmd += ["-ml", str(max_len)]
        if self.asr_suppress_nst.get():
            # 抑制非语音 token（♪、[BLANK_AUDIO]、<|...|> 等）
            cmd += ["-sns"]
        lcs = self.asr_lcs_dedup.get().strip()
        if lcs and lcs != "off":
            cmd += ["--lcs-dedup", lcs]
            try:
                n = int(self.asr_lcs_min_length.get() or 0)
            except (TypeError, ValueError):
                n = 0
            if n > 0:
                cmd += ["--lcs-min-length", str(n)]
        if self.asr_split_on_punct.get():
            cmd += ["-sp"]

        # crispasr 无法向含中文等非 ASCII 字符的路径写 SRT（实测会报
        # "cannot write SRT"），因此先让 exe 输出到 ASCII 临时路径，
        # 识别完成后再用 Python 移动到目标位置（Python 支持 Unicode 路径）。
        tmp_base = os.path.join(tempfile.gettempdir(), f"crispasr_out_{os.getpid()}")
        cmd += ["-osrt", "-of", tmp_base]
        cmd += ["-pp"]

        dev = self.device_var.get()
        if dev.startswith("GPU"):
            cmd += ["--gpu-backend", "vulkan"]
        elif dev.startswith("CPU"):
            cmd += ["-ng"]

        self._log("命令: " + subprocess.list2cmdline(cmd))
        self._update_progress(int(file_idx / total_files * 100),
                              f"转写 {file_idx + 1}/{total_files}: 0%")

        self.process = subprocess.Popen(
            cmd, cwd=APP_DIR,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW)

        # 识别进度：crispasr -pp 每完成一个切片（约 30s 音频）输出一行
        #   crispasr: progress =  50% (1/2 slices)
        # whisper 后端还会输出 whisper_print_progress_callback: progress =  10%
        # 把识别百分比映射到本文件的识别阶段区间 [0, span]，并保持单调不回退
        progress_re = re.compile(r"progress\s*=\s*(\d+)\s*%")
        last_asr_pct = -1

        def report_asr_progress(pct: int):
            nonlocal last_asr_pct
            pct = max(0, min(100, pct))
            if pct <= last_asr_pct:
                return
            last_asr_pct = pct
            overall = int((file_idx + (pct / 100.0) * span) / total_files * 100)
            self._update_progress(overall,
                                  f"转写 {file_idx + 1}/{total_files}: {pct}%")

        for line in self.process.stdout:
            if self.stop_flag:
                break
            line = line.rstrip("\n")
            if not line.strip():
                continue
            m = progress_re.search(line)
            if m:
                report_asr_progress(int(m.group(1)))
                continue
            self._log(line)

        self.process.wait()
        self.process = None

        if self.stop_flag:
            self._log("⚠ 已手动停止")
            return False

        tmp_srt = tmp_base + ".srt"
        if os.path.isfile(tmp_srt):
            if self.asr_clean_punct.get():
                try:
                    subs = parse_srt(tmp_srt)
                    neg_fixed = fix_negative_timestamps(subs)
                    cleaned, dropped = clean_punct_garbage(
                        subs, int(self.asr_max_punct_run.get() or 2))
                    ov_fixed = fix_timeline_overlaps(cleaned)
                    if neg_fixed:
                        self._log(f"🧹 已修复 {neg_fixed} 条负毫秒时间码")
                    if dropped:
                        self._log(f"🧹 已清理 {dropped} 条纯标点/空白/喘息字幕")
                    if ov_fixed:
                        self._log(f"🧹 已调整 {ov_fixed} 处时间轴重叠")
                    # 长台词安全网：超过单条最大字数的字幕按标点再切分
                    try:
                        split_max = int(self.asr_max_segment_len.get() or 0)
                    except (TypeError, ValueError):
                        split_max = 0
                    split_n = 0
                    if split_max > 0:
                        cleaned, split_n = split_long_subtitles(cleaned, split_max)
                        fix_timeline_overlaps(cleaned)  # 切分后时间可能重叠，再排一次
                        if split_n:
                            self._log(f"🧹 已把长台词切分为 {split_n} 条短字幕")
                    if neg_fixed or dropped or ov_fixed or split_n:
                        write_srt(cleaned, tmp_srt)
                except Exception as e:
                    self._log(f"⚠ 字幕清理失败（保留原结果）: {e}")
            self._ensure_utf8_bom(tmp_srt)
            try:
                os.makedirs(os.path.dirname(srt_path) or ".", exist_ok=True)
                # 目标已有旧文件时先删除，确保可覆盖
                if os.path.isfile(srt_path):
                    try:
                        os.remove(srt_path)
                    except OSError:
                        pass
                shutil.move(tmp_srt, srt_path)
                return True
            except OSError as e:
                self._log(f"❌ 保存 SRT 到目标路径失败: {e}")
                try:
                    os.remove(tmp_srt)
                except OSError:
                    pass
                return False
        self._log("❌ 未生成 SRT 文件")
        return False

    # ---------------- 工具 ----------------
    @staticmethod
    def _wav_duration(path: str) -> float | None:
        """读 WAV 头得到时长（秒）。比调 ffprobe 快，且不依赖外部进程。"""
        try:
            import wave
            with wave.open(path, "rb") as w:
                return w.getnframes() / float(w.getframerate())
        except Exception:
            return None

    def _probe_audio_stream(self, path: str) -> tuple[float, float] | None:
        """用 ffprobe 读音频流的 (采样率, 容器时间戳时长)。失败返回 None。"""
        ffprobe = resolve_ffprobe(self.ffmpeg_path_var.get())
        if not ffprobe:
            return None
        try:
            cmd = [ffprobe, "-v", "error", "-select_streams", "a:0",
                   "-show_entries", "stream=sample_rate,duration",
                   "-show_entries", "format=duration", "-of", "json", path]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)
            data = json.loads(proc.stdout.decode("utf-8", "replace"))
            st = (data.get("streams") or [{}])[0]
            src_sr = float(st.get("sample_rate") or 0)
            dur = st.get("duration") or (data.get("format") or {}).get("duration")
            dur = float(dur or 0)
            if src_sr <= 0 or dur <= 0:
                return None
            return src_sr, dur
        except Exception:
            return None

    def _align_audio_timeline(self, ffmpeg: str, in_path: str, wav_path: str,
                              sr: int) -> str | None:
        """校验提取出的 WAV 时长是否与容器时间戳一致，不一致则用 asetrate 变速重提。

        部分视频的 AAC 音轨 stts 表与每帧实际解码出的样本数不匹配（典型如
        48000Hz 音轨被错标成 44100Hz）：ffmpeg 按解码数据量提取出的音频，会比
        播放器按容器时间戳播放的那条时间轴长 8%~9%。ASR 若基于这条被拉长的
        音频打时间戳，字幕就会整体偏长，且越往后越滞后于画面。

        注意：这里必须用 asetrate 变速，不能用 aresample 的 async=1——后者达到
        硬补偿阈值时做的是 trimming/filling，会直接丢掉 ~9% 的音频内容导致缺词。

        返回修正后的 wav 路径；无需修正或修正失败时返回 None。
        """
        got = self._wav_duration(wav_path)
        info = self._probe_audio_stream(in_path)
        if not got or not info or got <= 0:
            return None
        src_sr, want = info
        ratio = got / want
        if abs(ratio - 1.0) <= 0.01:
            return None
        if not (0.5 <= ratio <= 2.0):
            self._log(f"⚠ 音频时间轴偏差过大（{ratio:.4f}x），不自动校正，请检查源文件")
            return None

        self._log(f"⚠ 检测到音频时间轴漂移：提取 {got:.2f}s vs 容器 {want:.2f}s"
                  f"（{ratio:.4f}x），自动校正中...")
        target_sr = src_sr * ratio
        fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="crispasr_fix_")
        os.close(fd)
        try:
            cmd = [ffmpeg, "-y", "-i", in_path, "-vn",
                   "-af", f"asetrate={target_sr:.4f},aresample={sr}",
                   "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", tmp]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
            if proc.returncode != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
                self._log("ffmpeg 输出: " + proc.stdout.decode("utf-8", "replace")[-500:])
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return None
            fixed = self._wav_duration(tmp)
            self._log(f"✔ 时间轴已校正：{fixed:.2f}s（容器 {want:.2f}s）")
            return tmp
        except Exception as e:
            self._log(f"⚠ 时间轴校正失败（沿用原音频）: {e}")
            try:
                os.remove(tmp)
            except OSError:
                pass
            return None

    def _preprocess_audio(self, in_path: str, sr: int = 16000,
                          align_to_container: bool = False) -> str | None:
        """用 ffmpeg 将任意音频/视频归一化为 16-bit / 单声道 / 指定采样率 WAV。

        这是修复 CosyVoice3 声音克隆「bake voice 失败」以及规避各种
        奇葩音频格式（24-bit、48kHz、立体声、非常规编码等）的关键步骤。
        采样率按后端要求区分：
          - cosyvoice3：16kHz（声纹提取 campplus 要求）
          - qwen3-tts ：24kHz（qwen3_tts 要求 voice prompt 为 24kHz，否则合成失败）

        align_to_container=True 时，额外校验 WAV 时长是否与容器时间戳一致，
        偏差超过 1% 会自动用 asetrate 变速重提，避免字幕时间轴漂移。

        返回临时 wav 路径（记入 self.tmp_files 以便统一清理），失败返回 None。
        """
        ffmpeg = self._ffmpeg_path()
        if not ffmpeg:
            self._log("❌ 未找到 ffmpeg，无法预处理音频（请将 ffmpeg 加入 PATH，"
                      "或在「字幕转写」页「程序与模型设置」中手动选择 ffmpeg.exe）")
            return None
        fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="crispasr_")
        os.close(fd)
        try:
            cmd = [ffmpeg, "-y", "-i", in_path, "-vn",
                   "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", tmp]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
            if proc.returncode != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
                self._log("ffmpeg 输出: " + proc.stdout.decode("utf-8", "replace")[-500:])
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return None

            if align_to_container:
                fixed = self._align_audio_timeline(ffmpeg, in_path, tmp, sr)
                if fixed:
                    self.tmp_files.append(tmp)   # 未校正的那份留待统一清理
                    tmp = fixed

            self.tmp_files.append(tmp)
            return tmp
        except Exception as e:
            self._log(f"❌ ffmpeg 预处理失败: {e}")
            return None

    def _cleanup_tmp(self):
        for p in list(self.tmp_files):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass
        self.tmp_files = []
        self.tmp_audio_path = None

    def _ensure_utf8_bom(self, path: str):
        try:
            with open(path, "rb") as f:
                data = f.read()
            if data.startswith(b"\xef\xbb\xbf"):
                return
            text = data.decode("utf-8")
            if any(ord(c) > 127 for c in text):
                with open(path, "wb") as f:
                    f.write(b"\xef\xbb\xbf" + data)
                self._log("已为 SRT 添加 UTF-8 BOM，提升播放器兼容性")
        except Exception:
            pass

    def _lang_code(self) -> str:
        label = self.lang_var.get()
        for l, code in LANGUAGES:
            if l == label:
                return code
        return "auto"

    def _stop_translate_server(self):
        if self.translate_server_proc is not None:
            stop_translate_server(self.translate_server_proc, self._log)
            self.translate_server_proc = None
        self.translate_server_port = 0

    def _ensure_translate_server(self) -> bool:
        """确保本地 crispasr 翻译服务已启动（批量翻译时复用同一进程，端口自动分配）"""
        if self.translate_server_proc is not None and self.translate_server_proc.poll() is None:
            return True
        port = find_free_port()
        self._log(f"正在启动本地 crispasr 翻译服务（自动分配端口 {port}）...")
        try:
            self.translate_server_proc = start_crispasr_chat_server(
                self._exe_path(),
                self.local_translate_model.get().strip(),
                port,
                gpu_layers=_var_int(self.local_translate_gpu_layers, -1),
                on_log=self._log)
            self.translate_server_port = port
            return True
        except Exception as e:
            self._log(f"启动 crispasr 翻译服务失败: {e}")
            self.translate_server_proc = None
            self.translate_server_port = 0
            return False

    def _on_cancel(self):
        self.stop_flag = True
        if self.process and self.process.poll() is None:
            self.process.terminate()
        if self.live_capture_proc is not None and self.live_capture_proc.poll() is None:
            self.live_capture_proc.terminate()
        if self.running and self.notebook.index("current") == self.TAB_LIVE:
            self._rt_state = "正在停止…"
            self._rt_state_color = "#b8860b"
            self._rt_refresh_status()
        self._log("正在停止...")

    def _on_finish_ui(self):
        self.progress.stop()
        self.progress["mode"] = "determinate"
        self.progress["value"] = 0
        self.progress_pct.set("0%")
        self.progress_var.set("就绪")
        self.run_btn.config(state="normal")
        self.cancel_btn.config(state="disabled")
        if hasattr(self, "rt_clear_btn"):
            self.rt_clear_btn.config(state="normal")
        self._on_tab_changed()

    def _on_close(self):
        if self.running:
            if not messagebox.askyesno("确认", "处理仍在进行，确定退出吗？"):
                return
            self._on_cancel()
        self._save_config()
        self._stop_translate_server()
        if self.live_capture_proc is not None:
            if self.live_capture_proc.poll() is None:
                try:
                    self.live_capture_proc.terminate()
                except Exception:
                    pass
            self.live_capture_proc = None
        if self.live_translate_proc is not None:
            stop_translate_server(self.live_translate_proc, None)
            self.live_translate_proc = None
        self.root.destroy()


# ---------------------------------------------------------------------------
# 模型管理对话框
# ---------------------------------------------------------------------------
class ModelManagerDialog(tk.Toplevel):
    """模型管理：在线下载 ASR / TTS / VAD / 分词器 / 对齐器 / 翻译模型到 models 目录，
    或导入外部模型文件（只登记路径，不复制）。下载支持断点续传与取消。"""

    CATEGORIES = [("全部", ""), ("ASR 模型", "asr"), ("TTS 模型", "tts"),
                  ("VAD 模型", "vad"), ("分词器", "tokenizer"),
                  ("对齐器", "aligner"), ("翻译模型", "translate")]

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title("模型管理（下载 / 导入外部模型）")
        self.geometry("940x640")
        self.minsize(780, 500)
        self.transient(app.root)
        self._dl_thread = None
        self._dl_stop = False
        self._rows = []
        self._build()
        self.refresh()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- 界面 ----------------
    def _build(self):
        pad = {"padx": 8, "pady": 4}
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="类别:").pack(side="left")
        self.cat_var = tk.StringVar(value="全部")
        cat_combo = ttk.Combobox(top, textvariable=self.cat_var, state="readonly", width=16,
                                 values=[c for c, _ in self.CATEGORIES])
        cat_combo.pack(side="left", padx=(4, 12))
        cat_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self.only_new_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="只看未安装", variable=self.only_new_var,
                        command=self.refresh).pack(side="left")
        # 下载源：国内连不上 huggingface.co 时切换为 hf-mirror.com
        ttk.Label(top, text="下载源:").pack(side="left", padx=(16, 0))
        self.endpoint_combo = ttk.Combobox(top, textvariable=self.app.hf_endpoint_var,
                                           width=28, values=HF_ENDPOINTS)
        self.endpoint_combo.pack(side="left", padx=(4, 0))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        sb = ttk.Scrollbar(body, orient="vertical")
        self.listbox = tk.Listbox(body, selectmode="extended", exportselection=False,
                                  activestyle="none")
        self.listbox.configure(yscrollcommand=sb.set)
        sb.configure(command=self.listbox.yview)
        self.listbox.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.listbox.bind("<<ListboxSelect>>", lambda e: self._on_select())
        self.listbox.bind("<Double-Button-1>", lambda e: self._start_download())

        self.detail_lbl = ttk.Label(self, text="", foreground="#555", justify="left", anchor="w")
        self.detail_lbl.pack(fill="x", padx=10, pady=(4, 2))
        self.bind("<Configure>", lambda e: self.detail_lbl.configure(
            wraplength=max(200, e.width - 40)))

        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=8, pady=4)
        self.btn_download = ttk.Button(btns, text="下载所选", command=self._start_download)
        self.btn_download.pack(side="left")
        ttk.Button(btns, text="自定义链接下载...", command=self._download_custom).pack(
            side="left", padx=(6, 0))
        self.btn_cancel = ttk.Button(btns, text="取消下载", command=self._cancel_download,
                                     state="disabled")
        self.btn_cancel.pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="导入外部模型...", command=self._import_external).pack(
            side="left", padx=(18, 0))
        ttk.Button(btns, text="移除外部引用", command=self._remove_external).pack(
            side="left", padx=(6, 0))
        ttk.Button(btns, text="打开 models 目录", command=self._open_models_dir).pack(
            side="left", padx=(6, 0))
        ttk.Button(btns, text="刷新", command=self.refresh).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="关闭", command=self._on_close).pack(side="right")

        self.dl_progress = ttk.Progressbar(self, mode="determinate")
        self.dl_progress.pack(fill="x", padx=8, pady=(0, 2))
        self.dl_status = ttk.Label(self, text="选择模型后点击「下载所选」（可多选）；已安装的模型显示 ✔",
                                   foreground="#555")
        self.dl_status.pack(fill="x", padx=10, pady=(0, 8))

    # ---------------- 列表 ----------------
    @staticmethod
    def _dest(item):
        return os.path.join(MODELS_DIR, item["file"])

    def _external_path_for(self, name):
        """按文件名在已导入的外部模型中查找"""
        for p in self.app.extra_models:
            if os.path.basename(p).lower() == name.lower():
                return p
        return None

    def _status(self, item):
        dest = self._dest(item)
        if os.path.isfile(dest):
            return "已安装"
        if os.path.isfile(dest + ".part"):
            return "续传"
        if self._external_path_for(item["file"]):
            return "外部导入"
        return "可下载"

    def _local_paths(self):
        """models 目录 + 外部导入的全部模型文件（含 tokenizer 等伴随文件）"""
        paths = []
        if os.path.isdir(MODELS_DIR):
            for fn in sorted(os.listdir(MODELS_DIR)):
                p = os.path.join(MODELS_DIR, fn)
                if os.path.isfile(p) and fn.lower().endswith(MODEL_EXTS):
                    paths.append(p)
        paths += [p for p in self.app.extra_models if os.path.isfile(p)]
        return paths

    def refresh(self):
        cat = dict(self.CATEGORIES).get(self.cat_var.get(), "")
        only_new = self.only_new_var.get()
        self._rows, lines = [], []
        if not only_new:
            lines.append("── 在线下载（保存到 models 目录）──")
            self._rows.append(None)
        listed = {os.path.normcase(self._dest(item)) for item in MODEL_CATALOG}
        for item in MODEL_CATALOG:
            if cat and item["cat"] != cat:
                continue
            status = self._status(item)
            if only_new and status == "已安装":
                continue
            mark = "✔" if status == "已安装" else ("◐" if status == "续传" else "○")
            lines.append(f" {mark}  {item['label']}   {fmt_size(item['mb'])}   [{status}]")
            self._rows.append(item)
        if not only_new:
            lines.append("── 本地模型（models 目录 / 外部导入，未收录于下载目录）──")
            self._rows.append(None)
            for path in self._local_paths():
                if os.path.normcase(path) in listed:
                    continue
                external = any(os.path.normcase(path) == os.path.normcase(p)
                               for p in self.app.extra_models)
                try:
                    size = fmt_size(os.path.getsize(path) / 1048576)
                except OSError:
                    size = ""
                lines.append(f" ·  {os.path.basename(path)}   {size}   "
                             f"[{'外部导入' if external else 'models 目录'}]")
                self._rows.append(path)

        sel = self.listbox.curselection()
        self.listbox.delete(0, "end")
        for text in lines:
            self.listbox.insert("end", text)
        if sel and sel[0] < len(lines):
            self.listbox.selection_set(sel[0])
        self._on_select()

    def _on_select(self):
        row = None
        sel = self.listbox.curselection()
        if sel and sel[0] < len(self._rows):
            row = self._rows[sel[0]]
        if isinstance(row, dict):
            text = (f"{row['label']}  |  仓库: {row['repo']}  |  文件: {row['file']}"
                    f"\n保存到: {self._dest(row)}"
                    + (f"\n说明: {row['note']}" if row.get("note") else ""))
        elif isinstance(row, str):
            text = f"本地模型: {row}"
        else:
            text = ""
        self.detail_lbl.config(text=text)

    def _selected(self):
        """列表中选中的有效行（目录条目 dict 或本地模型路径 str）"""
        return [self._rows[i] for i in self.listbox.curselection()
                if i < len(self._rows) and self._rows[i] is not None]

    # ---------------- 下载 ----------------
    def _busy(self):
        return self._dl_thread is not None and self._dl_thread.is_alive()

    def _set_busy(self, busy):
        self.btn_download.config(state="disabled" if busy else "normal")
        self.btn_cancel.config(state="normal" if busy else "disabled")
        self.endpoint_combo.config(state="disabled" if busy else "normal")
        if not busy:
            self.dl_progress["value"] = 0

    def _ui(self, fn):
        """下载线程 → 主线程更新界面；对话框已关闭时忽略"""
        def _run():
            try:
                fn()
            except tk.TclError:
                pass
        self.app.ui_queue.put(_run)

    def _start_download(self, items=None):
        if self._busy():
            messagebox.showinfo("提示", "已有下载任务在进行中", parent=self)
            return
        if items is None:
            items = [r for r in self._selected() if isinstance(r, dict)]
            items = [i for i in items if not os.path.isfile(self._dest(i))]
            if not items:
                messagebox.showinfo("提示", "请先在列表中选择未安装的模型（可多选）", parent=self)
                return
        # 下载源在主线程读取：下载线程内不再访问 tkinter 变量
        endpoint = self.app.hf_endpoint_var.get().strip().rstrip("/") or DEFAULT_HF_ENDPOINT
        if not endpoint.lower().startswith(("http://", "https://")):
            messagebox.showerror("错误", f"下载源地址无效：\n{endpoint}", parent=self)
            return
        os.makedirs(MODELS_DIR, exist_ok=True)
        self._dl_stop = False
        self._set_busy(True)
        self._dl_thread = threading.Thread(
            target=self._download_worker, args=(items, endpoint), daemon=True)
        self._dl_thread.start()

    def _download_worker(self, items, endpoint):
        total = len(items)
        done, failed = 0, 0
        try:
            for n, item in enumerate(items, 1):
                if self._dl_stop:
                    break
                dest = self._dest(item)
                self._ui(lambda n=n, item=item: self.dl_status.config(
                    text=f"({n}/{total}) 正在下载 {item['file']} ..."))
                try:
                    download_file(
                        catalog_url(item, endpoint), dest,
                        on_progress=lambda d, t, s, n=n: self._on_dl_progress(n, total, d, t, s),
                        check_stop=lambda: self._dl_stop,
                        log=self.app._log)
                    done += 1
                    self.app._log(f"✅ 模型下载完成: {dest}")
                except DownloadCancelled:
                    self.app._log(f"⏸ 已取消下载（已下载部分保留，可续传）: {item['file']}")
                    break
                except Exception as e:
                    failed += 1
                    self.app._log(f"❌ 模型下载失败: {item['file']} — {e}")
        finally:
            self._ui(lambda: self._on_dl_done(done, failed, cancelled=self._dl_stop))

    def _on_dl_progress(self, idx, total, done, length, speed):
        frac = (idx - 1) / total + ((done / length) / total if length else 0)
        self.dl_progress["value"] = max(0, min(100, frac * 100))
        pct = f"{done / length * 100:.0f}%" if length else "--"
        self.dl_status.config(
            text=f"({idx}/{total}) {done / 1048576:.1f} MB  {pct}  {speed / 1048576:.2f} MB/s")

    def _on_dl_done(self, done, failed, cancelled=False):
        self._set_busy(False)
        self.app._rebuild_model_lists()
        self.refresh()
        if cancelled:
            self.dl_status.config(text="下载已取消（未完成的文件下次可续传）")
        else:
            self.dl_status.config(text=f"下载结束：成功 {done} 个，失败 {failed} 个")

    def _cancel_download(self):
        if self._busy():
            self._dl_stop = True
            self.dl_status.config(text="正在取消下载...")

    def _download_custom(self):
        """用直链下载目录以外的模型（如其他 Hugging Face 仓库的 GGUF）"""
        if self._busy():
            messagebox.showinfo("提示", "已有下载任务在进行中", parent=self)
            return
        url = (simpledialog.askstring(
            "自定义下载链接", "模型文件的直链（下载到 models 目录，支持断点续传）：",
            parent=self, width=120) or "").strip()
        if not url:
            return
        name = urllib.parse.unquote(os.path.basename(urllib.parse.urlparse(url).path) or "")
        if not name.lower().endswith(MODEL_EXTS):
            name = (simpledialog.askstring(
                "文件名", "无法从链接识别文件名，请输入保存用的文件名（.gguf / .bin）：",
                parent=self) or "").strip()
        name = os.path.basename(name)
        if not name.lower().endswith(MODEL_EXTS):
            messagebox.showerror("错误", "文件名必须以 .gguf 或 .bin 结尾", parent=self)
            return
        self._start_download([{"kind": "cat", "label": name, "file": name, "mb": 0,
                               "note": "自定义链接", "url": url}])

    # ---------------- 外部模型 ----------------
    def _import_external(self):
        """导入外部模型文件：只登记路径，不复制文件"""
        paths = filedialog.askopenfilenames(
            parent=self, title="选择模型文件（ASR / 对齐器 / VAD / TTS / tokenizer）",
            filetypes=[("模型文件", "*.gguf *.bin"), ("所有文件", "*.*")])
        added = []
        for p in paths:
            p = os.path.abspath(p)
            if p not in self.app.extra_models:
                self.app.extra_models.append(p)
                added.append(p)
        if not added:
            return
        self.app._save_config()
        self.app._rebuild_model_lists()
        self.refresh()
        for p in added:
            self.app._log(f"已导入外部模型: {p}")
        messagebox.showinfo(
            "导入成功", f"已导入 {len(added)} 个外部模型（只登记路径，不复制文件）。\n"
                         "ASR / 对齐器 / VAD / 声音克隆模型已按用途加入主界面的下拉框。", parent=self)

    def _remove_external(self):
        """移除外部模型的引用（不删除文件本身）"""
        targets = []
        for row in self._selected():
            if isinstance(row, str):
                targets.append(row)
            elif isinstance(row, dict):
                p = self._external_path_for(row["file"])
                if p:
                    targets.append(p)
        targets = [p for p in targets if p in self.app.extra_models]
        if not targets:
            messagebox.showinfo("提示", "请先选择带有 [外部导入] 标记的模型", parent=self)
            return
        if not messagebox.askyesno(
                "确认", "仅移除引用，不删除模型文件本身。确定移除？\n\n" + "\n".join(targets),
                parent=self):
            return
        for p in targets:
            self.app.extra_models.remove(p)
        self.app._save_config()
        self.app._rebuild_model_lists()
        self.refresh()

    def _open_models_dir(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        try:
            os.startfile(MODELS_DIR)
        except OSError as e:
            messagebox.showerror("错误", f"无法打开目录：\n{MODELS_DIR}\n{e}", parent=self)

    def _on_close(self):
        if self._busy():
            if not messagebox.askyesno(
                    "确认", "下载仍在进行，关闭将取消下载（已下载部分保留，可续传）。确定关闭吗？",
                    parent=self):
                return
            self._dl_stop = True
        self.destroy()


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    CrispASRGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
