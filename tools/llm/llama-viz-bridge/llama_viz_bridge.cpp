// llama_viz_bridge.cpp
//
// Zero-dependency C++17 HTTP + SSE bridge server for the LLM Visualizer.
// Hooks llama.cpp's `llama_context_params.cb_eval` to inspect every evaluated
// `ggml_tensor` inside the live `ggml_cgraph`:
//   - GET  /health
//   - GET  /graph   (normalized `llm-dataflow-skeleton` JSON built from ggml_cgraph)
//   - POST /infer   (SSE stream: tokens, layer, generated, done + Logit Lens)
//   - GET  /tensor?node=<nodeId>&token=<pos>
//
// Build: see CMakeLists.txt or Makefile in this directory.
// Usage:
//   ./llama-viz-bridge --model /path/to/model.gguf --port 8081 --ctx 2048 --no-flash-attn

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <ggml.h>
#include <ggml-backend.h>
#include <llama.h>

namespace {

static std::atomic<bool> g_running{true};

static void handle_sigint(int) {
    g_running.store(false);
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON helpers
// ---------------------------------------------------------------------------

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string json_str(const std::string & s) {
    return "\"" + json_escape(s) + "\"";
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << v;
    std::string s = oss.str();
    // Trim redundant trailing zeros after decimal point
    auto dot = s.find('.');
    if (dot != std::string::npos) {
        while (s.size() > dot + 2 && s.back() == '0') s.pop_back();
        if (s.size() == dot + 2 && s.back() == '0') s.erase(dot);
    }
    if (s == "-0") s = "0";
    return s;
}

// Extract a string field from a flat JSON request body (e.g. {"prompt": "..."})
bool json_get_string(const std::string & body, const std::string & key, std::string & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = body.find(needle);
    if (pos == std::string::npos) return false;
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
    if (pos >= body.size() || body[pos] != '\"') return false;
    ++pos;
    std::string val;
    while (pos < body.size()) {
        char c = body[pos++];
        if (c == '\"') {
            out = val;
            return true;
        }
        if (c == '\\' && pos < body.size()) {
            char e = body[pos++];
            switch (e) {
                case '\"': val.push_back('\"'); break;
                case '\\': val.push_back('\\'); break;
                case '/':  val.push_back('/'); break;
                case 'b':  val.push_back('\b'); break;
                case 'f':  val.push_back('\f'); break;
                case 'n':  val.push_back('\n'); break;
                case 'r':  val.push_back('\r'); break;
                case 't':  val.push_back('\t'); break;
                default:   val.push_back(e); break;
            }
        } else {
            val.push_back(c);
        }
    }
    return false;
}

bool json_get_int(const std::string & body, const std::string & key, int & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = body.find(needle);
    if (pos == std::string::npos) return false;
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
    if (pos >= body.size()) return false;
    char * endp = nullptr;
    long v = std::strtol(body.c_str() + pos, &endp, 10);
    if (endp == body.c_str() + pos) return false;
    out = static_cast<int>(v);
    return true;
}

bool json_get_bool(const std::string & body, const std::string & key, bool & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = body.find(needle);
    if (pos == std::string::npos) return false;
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
    if (body.compare(pos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (body.compare(pos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

std::string url_decode(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            char hex[3] = { in[i + 1], in[i + 2], '\0' };
            char * endp = nullptr;
            long v = std::strtol(hex, &endp, 16);
            if (endp == hex + 2) {
                out.push_back(static_cast<char>(v));
                i += 2;
                continue;
            }
        } else if (in[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(in[i]);
    }
    return out;
}

std::unordered_map<std::string, std::string> parse_query(const std::string & query) {
    std::unordered_map<std::string, std::string> out;
    size_t start = 0;
    while (start < query.size()) {
        size_t amp = query.find('&', start);
        if (amp == std::string::npos) amp = query.size();
        std::string pair = query.substr(start, amp - start);
        size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            out[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
        } else if (!pair.empty()) {
            out[url_decode(pair)] = "";
        }
        start = amp + 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Data structures shared across graph capture, cb_eval, and HTTP endpoints
// ---------------------------------------------------------------------------

struct BridgeConfig {
    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 8081;
    int n_ctx = 2048;
    int n_gpu_layers = 0;
    bool flash_attn = false; // Default OFF so kq_soft_max-* tensors are inspectable
};

struct TokenInfo {
    int32_t id = 0;
    std::string text;
    int pos = 0;
};

struct ExpertWeight {
    int id = 0;
    float weight = 0.0f;
};

struct AttnTopEntry {
    int from_pos = 0;
    float weight = 0.0f;
};

struct LogitEntry {
    int id = -1;
    std::string token;
    float prob = 0.0f;
    float logit = 0.0f;
};

struct TensorSnapshot {
    std::string node_id;
    int token_pos = 0;
    std::vector<int64_t> shape;
    std::string dtype = "f32";
    float rms = 0.0f;
    float min_val = 0.0f;
    float max_val = 0.0f;
    float mean = 0.0f;
    float sparsity = 0.0f;
    std::vector<float> sample_values; // 32 downsampled points
    std::vector<ExpertWeight> active_experts;
    std::vector<std::string> attn_tokens;
    std::vector<float> attn_scores;
};

struct CapturedOp {
    const ggml_tensor * ptr = nullptr;
    std::string raw_name;
    enum ggml_op op = GGML_OP_NONE;
    int unary_op = -1;
    enum ggml_type dtype = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 1;
    std::vector<const ggml_tensor *> srcs;
    int layer = -1;
};

struct SkeletonNode {
    std::string id;
    std::string op;
    std::string label;
    std::string section;
    int layer = -1;
    std::vector<std::string> inputs;
    std::string output;
    std::string weight_tensor;
    std::string operation_desc;
    std::string ggml_name;
    int heads = 0;
    int head_dim = 0;
    int groups = 0;
    int top_k = 0;
};

struct SkeletonEdge {
    std::string from;
    std::string to;
    std::string tensor;
    std::string kind = "data";
};

struct SkeletonTensor {
    std::string id;
    std::string label;
    std::vector<int64_t> shape;
    std::string dtype = "f32";
    std::string role = "activation"; // input | activation | parameter
};

// ---------------------------------------------------------------------------
// GGML tensor utilities: layout-op folding, name/layer parsing, float readback
// ---------------------------------------------------------------------------

bool is_layout_op(enum ggml_op op) {
    return op == GGML_OP_VIEW ||
           op == GGML_OP_CONT ||
           op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE ||
           op == GGML_OP_CPY ||
           op == GGML_OP_DUP ||
           op == GGML_OP_NONE;
}

// Parse llama.cpp tensor layer suffix (e.g. "attn_norm-12" -> 12, "blk.3.attn_q.weight" -> 3)
int parse_layer_from_name(const std::string & name) {
    // Pattern 1: trailing "-<digits>"
    auto dash = name.rfind('-');
    if (dash != std::string::npos && dash + 1 < name.size()) {
        bool all_digits = true;
        for (size_t i = dash + 1; i < name.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            return std::atoi(name.c_str() + dash + 1);
        }
    }
    // Pattern 2: "blk.<digits>."
    auto blk = name.find("blk.");
    if (blk != std::string::npos) {
        size_t p = blk + 4;
        size_t q = p;
        while (q < name.size() && std::isdigit(static_cast<unsigned char>(name[q]))) ++q;
        if (q > p) {
            return std::atoi(name.substr(p, q - p).c_str());
        }
    }
    return -1;
}

std::string strip_layer_suffix(const std::string & name) {
    auto dash = name.rfind('-');
    if (dash != std::string::npos && dash + 1 < name.size()) {
        bool all_digits = true;
        for (size_t i = dash + 1; i < name.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            return name.substr(0, dash);
        }
    }
    return name;
}

std::string sanitize_id(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '_' || c == '.' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "node";
    return out;
}

bool starts_with(const std::string & s, const char * prefix) {
    size_t len = std::strlen(prefix);
    return s.size() >= len && s.compare(0, len, prefix) == 0;
}

bool contains_ci(const std::string & s, const char * sub) {
    std::string ls = s;
    std::string lsub(sub);
    for (char & c : ls) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (char & c : lsub) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ls.find(lsub) != std::string::npos;
}

// Read up to max_elems float32 values from a ggml_tensor via ggml_backend_tensor_get.
bool read_tensor_floats(const ggml_tensor * t, std::vector<float> & out, size_t max_elems = 65536) {
    if (!t || !t->data) return false;
    const int64_t total = ggml_nelements(t);
    if (total <= 0) return false;
    const size_t count = static_cast<size_t>(std::min<int64_t>(total, static_cast<int64_t>(max_elems)));

    if (t->type == GGML_TYPE_F32) {
        out.resize(count);
        ggml_backend_tensor_get(t, out.data(), 0, count * sizeof(float));
        return true;
    }
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(count);
        ggml_backend_tensor_get(t, tmp.data(), 0, count * sizeof(ggml_fp16_t));
        out.resize(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = ggml_fp16_to_fp32(tmp[i]);
        }
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp(count);
        ggml_backend_tensor_get(t, tmp.data(), 0, count * sizeof(ggml_bf16_t));
        out.resize(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = ggml_bf16_to_fp32(tmp[i]);
        }
        return true;
    }
    if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> tmp(count);
        ggml_backend_tensor_get(t, tmp.data(), 0, count * sizeof(int32_t));
        out.resize(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = static_cast<float>(tmp[i]);
        }
        return true;
    }
    return false;
}

// Compute summary statistics and a 32-point downsampled sparkline from a float buffer.
void compute_tensor_stats(const std::vector<float> & vals, TensorSnapshot & snap) {
    if (vals.empty()) return;
    double sum = 0.0;
    double sum_sq = 0.0;
    float mn = vals[0];
    float mx = vals[0];
    size_t near_zero = 0;

    for (float v : vals) {
        if (!std::isfinite(v)) continue;
        sum += v;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        if (std::fabs(v) < 1e-3f) ++near_zero;
    }

    const double n = static_cast<double>(vals.size());
    snap.mean = static_cast<float>(sum / n);
    snap.rms = static_cast<float>(std::sqrt(sum_sq / n));
    snap.min_val = mn;
    snap.max_val = mx;
    snap.sparsity = static_cast<float>(static_cast<double>(near_zero) / n);

    constexpr size_t kSparkPoints = 32;
    snap.sample_values.clear();
    snap.sample_values.reserve(kSparkPoints);
    if (vals.size() <= kSparkPoints) {
        for (float v : vals) snap.sample_values.push_back(std::isfinite(v) ? v : 0.0f);
    } else {
        const double stride = static_cast<double>(vals.size()) / static_cast<double>(kSparkPoints);
        for (size_t i = 0; i < kSparkPoints; ++i) {
            size_t idx = static_cast<size_t>(i * stride);
            if (idx >= vals.size()) idx = vals.size() - 1;
            float v = vals[idx];
            snap.sample_values.push_back(std::isfinite(v) ? v : 0.0f);
        }
    }
}

// Extract logical shape in visualizer order ([T, D] or [H, T, D]) from ggml ne[0..3]
std::vector<int64_t> ggml_shape_to_viz(const ggml_tensor * t) {
    if (!t) return {1};
    int nd = ggml_n_dims(t);
    if (nd <= 1) return { t->ne[0] };
    if (nd == 2) return { t->ne[1], t->ne[0] };
    if (nd == 3) return { t->ne[2], t->ne[1], t->ne[0] };
    return { t->ne[3], t->ne[2], t->ne[1], t->ne[0] };
}

// Map a GGML op + tensor name into a normalized llm-dataflow-skeleton op + section
std::pair<std::string, std::string> classify_ggml_op(const CapturedOp & cop, bool has_weight_src) {
    const std::string & name = cop.raw_name;
    const std::string base = strip_layer_suffix(name);

    // Determine section
    std::string section = "attention";
    if (starts_with(base, "inp_embd") || starts_with(base, "token_embd") || cop.op == GGML_OP_GET_ROWS) {
        section = "embedding";
    } else if (starts_with(base, "result_norm") || starts_with(base, "result_output") || base == "output") {
        section = "output";
    } else if (contains_ci(base, "ssm")) {
        section = "ssm";
    } else if (starts_with(base, "ffn") || starts_with(base, "l_out") || contains_ci(base, "moe")) {
        section = "mlp";
    } else if (cop.layer < 0) {
        section = "embedding";
    }

    // Determine normalized op
    std::string op_name = "linear";
    switch (cop.op) {
        case GGML_OP_GET_ROWS:
            op_name = "embedding_lookup";
            break;
        case GGML_OP_RMS_NORM:
            op_name = "rmsnorm";
            break;
        case GGML_OP_NORM:
            op_name = "layernorm";
            break;
        case GGML_OP_ROPE:
            op_name = "rope";
            break;
        case GGML_OP_SOFT_MAX:
            op_name = "softmax";
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            op_name = "weighted_values";
            break;
        case GGML_OP_MUL_MAT_ID:
            op_name = "moe_experts";
            section = "mlp";
            break;
        case GGML_OP_MUL_MAT:
            if (!has_weight_src && starts_with(base, "kq")) {
                op_name = "qk_dot";
            } else if (!has_weight_src && (starts_with(base, "kqv") || starts_with(base, "attn"))) {
                op_name = "weighted_values";
            } else {
                op_name = "linear";
            }
            break;
        case GGML_OP_ADD:
            if (starts_with(base, "ffn_inp") || starts_with(base, "l_out") || starts_with(base, "attn_out")) {
                op_name = "residual_add";
            } else {
                op_name = "add";
            }
            break;
        case GGML_OP_MUL:
            op_name = "multiply";
            break;
        case GGML_OP_SCALE:
            op_name = "scale";
            break;
        case GGML_OP_DIAG_MASK_INF:
            op_name = "causal_mask";
            break;
        case GGML_OP_SSM_SCAN:
            op_name = "ssm_scan";
            section = "ssm";
            break;
        case GGML_OP_SSM_CONV:
            op_name = "conv1d";
            section = "ssm";
            break;
        case GGML_OP_ARGSORT:
            op_name = "topk";
            section = "mlp";
            break;
        case GGML_OP_UNARY:
            if (cop.unary_op == GGML_UNARY_OP_SILU) op_name = "silu";
            else if (cop.unary_op == GGML_UNARY_OP_GELU || cop.unary_op == GGML_UNARY_OP_GELU_QUICK) op_name = "gelu";
            else if (cop.unary_op == GGML_UNARY_OP_RELU) op_name = "relu";
            else if (cop.unary_op == GGML_UNARY_OP_SIGMOID) op_name = "sigmoid";
            else if (cop.unary_op == GGML_UNARY_OP_TANH) op_name = "tanh";
            else op_name = "silu";
            break;
        default:
            op_name = "linear";
            break;
    }

    return { op_name, section };
}

// ---------------------------------------------------------------------------
// Core Bridge Server State
// ---------------------------------------------------------------------------

enum class EvalMode {
    IDLE = 0,
    CAPTURE_GRAPH = 1,
    INFER_STREAM = 2,
};

struct LlamaBridge {
    BridgeConfig cfg;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;

    std::string model_name;
    std::string architecture;
    int n_layers = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int n_ctx_train = 0;
    int vocab_size = 0;

    std::mutex exec_mutex;

    // Graph capture state
    EvalMode eval_mode = EvalMode::IDLE;
    std::vector<CapturedOp> captured_ops;
    std::unordered_map<const ggml_tensor *, size_t> captured_index;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> layout_alias;

    // Normalized skeleton state (cached after warm-up cgraph inspection)
    std::string graph_json;
    // Map raw ggml tensor name (and layer-stripped base name) -> skeleton node ID
    std::unordered_map<std::string, std::string> ggml_to_node_id;
    std::unordered_map<int, int> layer_to_rep_layer;

    // Live inference state (active during POST /infer)
    int stream_fd = -1;
    bool stream_logit_lens = true;
    int active_token_pos = 0;
    std::vector<TokenInfo> active_tokens;
    std::unordered_map<int, std::map<std::string, TensorSnapshot>> pending_layer_stats;
    std::unordered_set<int> emitted_layers;

    // Captured weight handles for Logit Lens projection
    const ggml_tensor * t_output_norm_w = nullptr;
    const ggml_tensor * t_lm_head_w = nullptr;
    std::vector<float> output_norm_w_f32;

    // Persistent snapshot cache for GET /tensor?node=<id>&token=<pos>
    std::mutex cache_mutex;
    std::unordered_map<std::string, TensorSnapshot> tensor_cache;
    std::vector<TokenInfo> last_tokens;
    std::vector<LogitEntry> last_top_probs;

    std::string token_piece(llama_token tok) const {
        char buf[256];
        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n < 0) return "";
        return std::string(buf, static_cast<size_t>(n));
    }

    std::vector<TokenInfo> tokenize(const std::string & prompt) const {
        std::vector<llama_token> raw(prompt.size() + 16);
        int n = llama_tokenize(
            vocab,
            prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            raw.data(),
            static_cast<int32_t>(raw.size()),
            true,
            true
        );
        if (n < 0) {
            raw.resize(static_cast<size_t>(-n));
            n = llama_tokenize(
                vocab,
                prompt.c_str(),
                static_cast<int32_t>(prompt.size()),
                raw.data(),
                static_cast<int32_t>(raw.size()),
                true,
                true
            );
        }
        std::vector<TokenInfo> out;
        for (int i = 0; i < n; ++i) {
            TokenInfo info;
            info.id = raw[i];
            info.text = token_piece(raw[i]);
            info.pos = i;
            out.push_back(std::move(info));
        }
        return out;
    }

    // Compute top-5 probabilities from a float logits vector of length vocab_size
    std::vector<LogitEntry> top_k_from_logits(const float * logits, int n_vocab, int k = 5) const {
        if (!logits || n_vocab <= 0) return {};
        float max_l = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }
        double sum_exp = 0.0;
        std::vector<std::pair<float, int>> top;
        top.reserve(static_cast<size_t>(k + 1));

        for (int i = 0; i < n_vocab; ++i) {
            float l = logits[i];
            sum_exp += std::exp(static_cast<double>(l - max_l));
            if (static_cast<int>(top.size()) < k) {
                top.push_back({l, i});
                std::push_heap(top.begin(), top.end(), [](const auto & a, const auto & b) {
                    return a.first > b.first; // min-heap by logit
                });
            } else if (l > top.front().first) {
                std::pop_heap(top.begin(), top.end(), [](const auto & a, const auto & b) {
                    return a.first > b.first;
                });
                top.back() = {l, i};
                std::push_heap(top.begin(), top.end(), [](const auto & a, const auto & b) {
                    return a.first > b.first;
                });
            }
        }

        std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) {
            return a.first > b.first;
        });

        std::vector<LogitEntry> res;
        res.reserve(top.size());
        for (const auto & item : top) {
            double p = std::exp(static_cast<double>(item.first - max_l)) / (sum_exp > 0.0 ? sum_exp : 1.0);
            LogitEntry entry;
            entry.id = item.second;
            entry.token = token_piece(static_cast<llama_token>(item.second));
            entry.prob = static_cast<float>(p);
            entry.logit = item.first;
            res.push_back(std::move(entry));
        }
        return res;
    }

    // Logit Lens: project intermediate hidden state `l_out-N` through output_norm + lm_head.
    // Supports F32/F16/BF16 lm_head weights directly; falls back to final llama logits on last layer.
    std::vector<LogitEntry> compute_logit_lens(const ggml_tensor * l_out, int layer_idx) {
        if (!l_out || n_embd <= 0) return {};
        if (layer_idx == n_layers - 1) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (logits) return top_k_from_logits(logits, vocab_size, 5);
        }
        if (!t_lm_head_w || !t_lm_head_w->data) return {};
        if (t_lm_head_w->type != GGML_TYPE_F32 &&
            t_lm_head_w->type != GGML_TYPE_F16 &&
            t_lm_head_w->type != GGML_TYPE_BF16) {
            return {};
        }

        // Read last token's hidden state vector [n_embd]
        std::vector<float> h_all;
        if (!read_tensor_floats(l_out, h_all, static_cast<size_t>(ggml_nelements(l_out)))) return {};
        if (static_cast<int>(h_all.size()) < n_embd) return {};
        const size_t offset = h_all.size() - static_cast<size_t>(n_embd);
        std::vector<float> h(h_all.begin() + static_cast<std::ptrdiff_t>(offset), h_all.end());

        // Apply RMSNorm using output_norm weight if captured
        double ss = 0.0;
        for (float v : h) ss += static_cast<double>(v) * static_cast<double>(v);
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + 1e-5f);
        for (int i = 0; i < n_embd; ++i) {
            float w = (i < static_cast<int>(output_norm_w_f32.size())) ? output_norm_w_f32[i] : 1.0f;
            h[i] = h[i] * inv_rms * w;
        }

        // Project h [n_embd] against lm_head [n_embd, vocab_size]
        const int rows = static_cast<int>(std::min<int64_t>(t_lm_head_w->ne[1], vocab_size));
        const int cols = static_cast<int>(std::min<int64_t>(t_lm_head_w->ne[0], n_embd));
        std::vector<float> logits(static_cast<size_t>(rows), 0.0f);

        if (t_lm_head_w->type == GGML_TYPE_F32) {
            std::vector<float> row_buf(static_cast<size_t>(cols));
            for (int r = 0; r < rows; ++r) {
                ggml_backend_tensor_get(
                    t_lm_head_w, row_buf.data(),
                    static_cast<size_t>(r) * static_cast<size_t>(cols) * sizeof(float),
                    static_cast<size_t>(cols) * sizeof(float)
                );
                float dot = 0.0f;
                for (int c = 0; c < cols; ++c) dot += h[c] * row_buf[c];
                logits[r] = dot;
            }
        } else if (t_lm_head_w->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> row_buf(static_cast<size_t>(cols));
            for (int r = 0; r < rows; ++r) {
                ggml_backend_tensor_get(
                    t_lm_head_w, row_buf.data(),
                    static_cast<size_t>(r) * static_cast<size_t>(cols) * sizeof(ggml_fp16_t),
                    static_cast<size_t>(cols) * sizeof(ggml_fp16_t)
                );
                float dot = 0.0f;
                for (int c = 0; c < cols; ++c) dot += h[c] * ggml_fp16_to_fp32(row_buf[c]);
                logits[r] = dot;
            }
        } else if (t_lm_head_w->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> row_buf(static_cast<size_t>(cols));
            for (int r = 0; r < rows; ++r) {
                ggml_backend_tensor_get(
                    t_lm_head_w, row_buf.data(),
                    static_cast<size_t>(r) * static_cast<size_t>(cols) * sizeof(ggml_bf16_t),
                    static_cast<size_t>(cols) * sizeof(ggml_bf16_t)
                );
                float dot = 0.0f;
                for (int c = 0; c < cols; ++c) dot += h[c] * ggml_bf16_to_fp32(row_buf[c]);
                logits[r] = dot;
            }
        }

        return top_k_from_logits(logits.data(), rows, 5);
    }

    // Write a single SSE event directly to the streaming client socket
    bool send_sse_event(const std::string & event_name, const std::string & data_json) const {
        if (stream_fd < 0) return false;
        std::string frame = "event: " + event_name + "\ndata: " + data_json + "\n\n";
        const char * ptr = frame.data();
        size_t rem = frame.size();
        while (rem > 0) {
            ssize_t n = ::send(stream_fd, ptr, rem, MSG_NOSIGNAL);
            if (n <= 0) return false;
            ptr += n;
            rem -= static_cast<size_t>(n);
        }
        return true;
    }

    void emit_layer_sse(int layer_idx, const std::vector<LogitEntry> & logit_lens) {
        if (emitted_layers.count(layer_idx)) return;
        emitted_layers.insert(layer_idx);

        std::ostringstream oss;
        oss << "{\"layer\":" << layer_idx
            << ",\"token_pos\":" << active_token_pos
            << ",\"node_stats\":{";

        bool first_node = true;
        auto it = pending_layer_stats.find(layer_idx);
        if (it != pending_layer_stats.end()) {
            for (const auto & kv : it->second) {
                const TensorSnapshot & s = kv.second;
                if (!first_node) oss << ",";
                first_node = false;
                oss << json_str(kv.first) << ":{"
                    << "\"rms\":" << json_num(s.rms)
                    << ",\"min\":" << json_num(s.min_val)
                    << ",\"max\":" << json_num(s.max_val)
                    << ",\"mean\":" << json_num(s.mean);

                if (!s.active_experts.empty()) {
                    oss << ",\"active_experts\":[";
                    for (size_t i = 0; i < s.active_experts.size(); ++i) {
                        if (i > 0) oss << ",";
                        oss << s.active_experts[i].id;
                    }
                    oss << "]";
                }
                if (!s.attn_scores.empty()) {
                    std::vector<AttnTopEntry> ranked;
                    ranked.reserve(s.attn_scores.size());
                    for (size_t i = 0; i < s.attn_scores.size(); ++i) {
                        ranked.push_back({ static_cast<int>(i), s.attn_scores[i] });
                    }
                    std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
                        return a.weight > b.weight;
                    });
                    if (ranked.size() > 4) ranked.resize(4);
                    oss << ",\"attn_top\":[";
                    for (size_t i = 0; i < ranked.size(); ++i) {
                        if (i > 0) oss << ",";
                        oss << "{\"from_pos\":" << ranked[i].from_pos
                            << ",\"weight\":" << json_num(ranked[i].weight) << "}";
                    }
                    oss << "]";
                }
                oss << "}";
            }
        }
        oss << "}";

        if (stream_logit_lens && !logit_lens.empty()) {
            oss << ",\"logit_lens\":[";
            for (size_t i = 0; i < logit_lens.size(); ++i) {
                if (i > 0) oss << ",";
                oss << "{\"token\":" << json_str(logit_lens[i].token)
                    << ",\"prob\":" << json_num(logit_lens[i].prob) << "}";
            }
            oss << "]";
        }
        oss << "}";

        send_sse_event("layer", oss.str());
    }

    // Build normalized `llm-dataflow-skeleton` JSON from captured ggml_cgraph ops
    void build_skeleton_from_captured_ops();
};

// ---------------------------------------------------------------------------
// ggml_cgraph -> llm-dataflow-skeleton converter (with layout folding & dedup)
// ---------------------------------------------------------------------------

void LlamaBridge::build_skeleton_from_captured_ops() {
    ggml_to_node_id.clear();
    layer_to_rep_layer.clear();

    auto resolve_src = [&](const ggml_tensor * t) -> const ggml_tensor * {
        int hops = 0;
        while (t && hops < 16) {
            auto it = layout_alias.find(t);
            if (it == layout_alias.end() || it->second == t) break;
            t = it->second;
            ++hops;
        }
        return t;
    };

    // Group non-layout ops by layer to deduplicate identical layer topologies
    std::map<int, std::vector<size_t>> ops_by_layer;
    std::vector<size_t> pre_ops;
    std::vector<size_t> out_ops;

    for (size_t i = 0; i < captured_ops.size(); ++i) {
        const auto & cop = captured_ops[i];
        if (is_layout_op(cop.op)) continue;
        std::string base = strip_layer_suffix(cop.raw_name);
        if (starts_with(base, "result_norm") || starts_with(base, "result_output")) {
            out_ops.push_back(i);
        } else if (cop.layer < 0) {
            pre_ops.push_back(i);
        } else {
            ops_by_layer[cop.layer].push_back(i);
        }
    }

    // Compute per-layer topology signature and pick representative layers
    std::unordered_map<std::string, int> sig_to_rep;
    std::vector<int> rep_layers;
    std::map<int, std::string> layer_attn_type;
    std::map<int, bool> layer_is_moe;

    for (int l = 0; l < n_layers; ++l) {
        std::ostringstream sig;
        bool has_ssm = false;
        bool has_moe = false;
        auto it = ops_by_layer.find(l);
        if (it != ops_by_layer.end()) {
            for (size_t idx : it->second) {
                const auto & cop = captured_ops[idx];
                bool has_weight = false;
                for (const ggml_tensor * src : cop.srcs) {
                    const ggml_tensor * resolved = resolve_src(src);
                    if (resolved && !captured_index.count(resolved)) {
                        has_weight = true;
                    }
                }
                auto [norm_op, norm_sec] = classify_ggml_op(cop, has_weight);
                sig << norm_sec << ":" << norm_op << ";";
                if (norm_op == "ssm_scan") has_ssm = true;
                if (norm_op == "moe_experts") has_moe = true;
            }
        }
        std::string s = sig.str();
        layer_attn_type[l] = has_ssm ? "ssm" : "full";
        layer_is_moe[l] = has_moe;
        if (n_layers <= 6) {
            rep_layers.push_back(l);
            layer_to_rep_layer[l] = l;
        } else {
            auto found = sig_to_rep.find(s);
            if (found == sig_to_rep.end()) {
                sig_to_rep[s] = l;
                rep_layers.push_back(l);
                layer_to_rep_layer[l] = l;
            } else {
                layer_to_rep_layer[l] = found->second;
            }
        }
    }

    std::unordered_set<int> rep_set(rep_layers.begin(), rep_layers.end());

    // Build clean, validator-compliant nodes, edges, and tensors matching
    // `generate_from_hf.py` and built-in skeleton structural conventions.
    std::vector<SkeletonNode> nodes;
    std::vector<SkeletonEdge> edges;
    std::map<std::string, SkeletonTensor> tensors;

    const int64_t seq_len = 8;
    const int64_t hidden = std::max<int64_t>(n_embd, 64);
    const int64_t v_size = std::max<int64_t>(vocab_size, 32000);
    const int64_t nh = std::max<int64_t>(n_head, 1);
    const int64_t nkv = std::max<int64_t>(n_head_kv > 0 ? n_head_kv : nh, 1);
    const int64_t hd = std::max<int64_t>(hidden / nh, 1);
    const int64_t max_pos = std::max<int64_t>(n_ctx_train > 0 ? n_ctx_train : cfg.n_ctx, 2048);
    int64_t detected_ffn_dim = hidden * 4;
    bool any_moe = false;
    bool any_ssm = false;

    // Input tokens tensor
    tensors["input.tokens"] = { "input.tokens", "Token IDs", { seq_len }, "int32", "input" };

    // Embedding lookup node
    {
        SkeletonNode emb;
        emb.id = "embed.lookup";
        emb.op = "embedding_lookup";
        emb.label = "Token embedding";
        emb.section = "embedding";
        emb.layer = -1;
        emb.inputs = { "input.tokens" };
        emb.output = "embed.out";
        emb.weight_tensor = "param.token_embd.weight";
        emb.operation_desc = "ggml_get_rows(token_embd.weight, inp_tokens)";
        emb.ggml_name = "inp_embd";
        nodes.push_back(emb);

        tensors["param.token_embd.weight"] = {
            "param.token_embd.weight", "Token Embedding Table", { v_size, hidden }, "f16", "parameter"
        };
        tensors["embed.out"] = {
            "embed.out", "Token Embeddings", { seq_len, hidden }, "f32", "activation"
        };
        ggml_to_node_id["inp_embd"] = emb.id;
    }

    // Populate representative layer columns matching built-in & HF skeleton conventions
    std::string prev_residual_node = "embed.lookup";
    std::string prev_residual_tensor = "embed.out";

    for (size_t rep_idx = 0; rep_idx < rep_layers.size(); ++rep_idx) {
        const int L = rep_layers[rep_idx];
        const std::string pfx = "L" + std::to_string(L);
        std::string cur_node = prev_residual_node;
        std::string cur_tensor = prev_residual_tensor;

        bool layer_has_moe = layer_is_moe[L];
        bool layer_has_ssm = (layer_attn_type[L] == "ssm");
        int64_t ffn_dim = hidden * 4;
        auto lit = ops_by_layer.find(L);
        if (lit != ops_by_layer.end()) {
            for (size_t idx : lit->second) {
                const auto & cop = captured_ops[idx];
                std::string base = strip_layer_suffix(cop.raw_name);
                if (cop.op == GGML_OP_MUL_MAT_ID || contains_ci(base, "moe")) layer_has_moe = true;
                if (starts_with(base, "ffn_up") || starts_with(base, "ffn_gate")) {
                    if (cop.ne[0] > 0) ffn_dim = cop.ne[0];
                }
            }
        }
        detected_ffn_dim = ffn_dim;
        if (layer_has_moe) any_moe = true;
        if (layer_has_ssm) any_ssm = true;

        // Subsequent representative columns begin with an `input` node connected via `residual` edge
        if (rep_idx > 0) {
            SkeletonNode inp;
            inp.id = pfx + ".input_node";
            inp.op = "input";
            inp.label = "Layer " + std::to_string(L + 1) + " residual in";
            inp.section = layer_has_ssm ? "ssm" : "attention";
            inp.layer = L;
            inp.output = pfx + ".in";
            inp.operation_desc = "Residual stream from previous layer";
            nodes.push_back(inp);

            tensors[inp.output] = { inp.output, "Layer Input", { seq_len, hidden }, "f32", "activation" };
            edges.push_back({ prev_residual_node, inp.id, prev_residual_tensor, "residual" });
            cur_node = inp.id;
            cur_tensor = inp.output;
        }

        auto add_node = [&](SkeletonNode n, const std::vector<int64_t> & out_shape, const std::string & out_label) {
            tensors[n.output] = { n.output, out_label, out_shape, "f32", "activation" };
            for (const auto & in_tid : n.inputs) {
                for (const auto & cand : nodes) {
                    if (cand.output == in_tid) {
                        edges.push_back({ cand.id, n.id, in_tid, "data" });
                        break;
                    }
                }
            }
            if (!n.ggml_name.empty()) {
                ggml_to_node_id[n.ggml_name] = n.id;
            }
            nodes.push_back(std::move(n));
        };

        auto add_param = [&](const std::string & tid, const std::string & label, const std::vector<int64_t> & shape) {
            tensors[tid] = { tid, label, shape, "f16", "parameter" };
        };

        // Pre-attention / Pre-SSM RMSNorm
        {
            const std::string w = "param.blk." + std::to_string(L) + ".attn_norm.weight";
            add_param(w, "Pre-Attn RMSNorm Weight", { hidden });
            SkeletonNode n;
            n.id = pfx + ".pre_attn";
            n.op = "rmsnorm";
            n.label = layer_has_ssm ? "Pre-SSM RMSNorm" : "Pre-attn RMSNorm";
            n.section = layer_has_ssm ? "ssm" : "attention";
            n.layer = L;
            n.inputs = { cur_tensor };
            n.output = pfx + ".pre_attn.out";
            n.weight_tensor = w;
            n.operation_desc = "GGML_OP_RMS_NORM (attn_norm-" + std::to_string(L) + ")";
            n.ggml_name = "attn_norm-" + std::to_string(L);
            add_node(std::move(n), { seq_len, hidden }, "Normalized Hidden");
        }

        std::string attn_res_node;
        std::string attn_res_tensor;

        if (layer_has_ssm) {
            const std::string w_in = "param.blk." + std::to_string(L) + ".ssm_in.weight";
            add_param(w_in, "SSM In Proj", { hidden, hidden });
            add_node({
                pfx + ".ssm_in", "linear", "SSM in projection", "ssm", L,
                { pfx + ".pre_attn.out" }, pfx + ".ssm_in.out", w_in,
                "GGML_OP_MUL_MAT (ssm_in-" + std::to_string(L) + ")",
                "ssm_in-" + std::to_string(L)
            }, { seq_len, hidden }, "SSM Input");

            add_node({
                pfx + ".ssm_scan", "ssm_scan", "Selective SSM scan", "ssm", L,
                { pfx + ".ssm_in.out" }, pfx + ".ssm_scan.out", "",
                "GGML_OP_SSM_SCAN (ssm_scan-" + std::to_string(L) + ")",
                "ssm_scan-" + std::to_string(L)
            }, { seq_len, hidden }, "SSM State Output");

            const std::string w_out = "param.blk." + std::to_string(L) + ".ssm_out.weight";
            add_param(w_out, "SSM Out Proj", { hidden, hidden });
            add_node({
                pfx + ".ssm_out", "linear", "SSM out projection", "ssm", L,
                { pfx + ".ssm_scan.out" }, pfx + ".ssm_out.out", w_out,
                "GGML_OP_MUL_MAT (ssm_out-" + std::to_string(L) + ")",
                "ssm_out-" + std::to_string(L)
            }, { seq_len, hidden }, "SSM Out");

            add_node({
                pfx + ".attn_res_op", "residual_add", "Residual add", "ssm", L,
                { cur_tensor, pfx + ".ssm_out.out" }, pfx + ".attn_res.out", "",
                "GGML_OP_ADD (ffn_inp-" + std::to_string(L) + ")",
                "ffn_inp-" + std::to_string(L)
            }, { seq_len, hidden }, "Post-SSM Residual");
            attn_res_node = pfx + ".attn_res_op";
            attn_res_tensor = pfx + ".attn_res.out";
        } else {
            const int64_t q_dim = nh * hd;
            const int64_t kv_dim = nkv * hd;
            const int gqa_groups = (nkv > 0 && nh >= nkv && (nh % nkv == 0)) ? static_cast<int>(nh / nkv) : 1;

            const std::string wq = "param.blk." + std::to_string(L) + ".attn_q.weight";
            const std::string wk = "param.blk." + std::to_string(L) + ".attn_k.weight";
            const std::string wv = "param.blk." + std::to_string(L) + ".attn_v.weight";
            const std::string wo = "param.blk." + std::to_string(L) + ".attn_output.weight";
            add_param(wq, "Q Projection", { q_dim, hidden });
            add_param(wk, "K Projection", { kv_dim, hidden });
            add_param(wv, "V Projection", { kv_dim, hidden });
            add_param(wo, "O Projection", { hidden, q_dim });

            add_node({
                pfx + ".q_proj", "linear", "Q projection", "attention", L,
                { pfx + ".pre_attn.out" }, pfx + ".q.out", wq,
                "GGML_OP_MUL_MAT (Qcur-" + std::to_string(L) + ")",
                "Qcur-" + std::to_string(L)
            }, { seq_len, q_dim }, "Q");

            add_node({
                pfx + ".k_proj", "linear", "K projection", "attention", L,
                { pfx + ".pre_attn.out" }, pfx + ".k.out", wk,
                "GGML_OP_MUL_MAT (Kcur-" + std::to_string(L) + ")",
                "Kcur-" + std::to_string(L)
            }, { seq_len, kv_dim }, "K");

            add_node({
                pfx + ".v_proj", "linear", "V projection", "attention", L,
                { pfx + ".pre_attn.out" }, pfx + ".v.out", wv,
                "GGML_OP_MUL_MAT (Vcur-" + std::to_string(L) + ")",
                "Vcur-" + std::to_string(L)
            }, { seq_len, kv_dim }, "V");

            add_node({
                pfx + ".q_reshape", "reshape_heads", "Q heads", "attention", L,
                { pfx + ".q.out" }, pfx + ".q_h.out", "",
                "Reshape Q to [H, T, Dh]", "",
                static_cast<int>(nh), static_cast<int>(hd)
            }, { nh, seq_len, hd }, "Q Heads");

            add_node({
                pfx + ".k_reshape", "reshape_heads", "K heads", "attention", L,
                { pfx + ".k.out" }, pfx + ".k_h.out", "",
                "Reshape K to [Hkv, T, Dh]", "",
                static_cast<int>(nkv), static_cast<int>(hd)
            }, { nkv, seq_len, hd }, "K Heads");

            add_node({
                pfx + ".v_reshape", "reshape_heads", "V heads", "attention", L,
                { pfx + ".v.out" }, pfx + ".v_h.out", "",
                "Reshape V to [Hkv, T, Dh]", "",
                static_cast<int>(nkv), static_cast<int>(hd)
            }, { nkv, seq_len, hd }, "V Heads");

            add_node({
                pfx + ".q_rope_op", "rope", "Q RoPE", "attention", L,
                { pfx + ".q_h.out" }, pfx + ".q_rope.out", "",
                "GGML_OP_ROPE (Qcur-" + std::to_string(L) + ")", "",
                static_cast<int>(nh), static_cast<int>(hd)
            }, { nh, seq_len, hd }, "Q Rotated");

            add_node({
                pfx + ".k_rope_op", "rope", "K RoPE", "attention", L,
                { pfx + ".k_h.out" }, pfx + ".k_rope.out", "",
                "GGML_OP_ROPE (Kcur-" + std::to_string(L) + ")", "",
                static_cast<int>(nkv), static_cast<int>(hd)
            }, { nkv, seq_len, hd }, "K Rotated");

            std::string k_for_attn = pfx + ".k_rope.out";
            std::string v_for_attn = pfx + ".v_h.out";
            if (gqa_groups > 1) {
                add_node({
                    pfx + ".k_repeat", "repeat_kv", "Repeat K heads", "attention", L,
                    { k_for_attn }, pfx + ".k_rep.out", "",
                    "Broadcast KV heads to Q heads", "",
                    static_cast<int>(nh), 0, gqa_groups
                }, { nh, seq_len, hd }, "K Broadcast");
                add_node({
                    pfx + ".v_repeat", "repeat_kv", "Repeat V heads", "attention", L,
                    { v_for_attn }, pfx + ".v_rep.out", "",
                    "Broadcast KV heads to Q heads", "",
                    static_cast<int>(nh), 0, gqa_groups
                }, { nh, seq_len, hd }, "V Broadcast");
                k_for_attn = pfx + ".k_rep.out";
                v_for_attn = pfx + ".v_rep.out";
            }

            add_node({
                pfx + ".qk_dot", "qk_dot", "QKᵀ dot products", "attention", L,
                { pfx + ".q_rope.out", k_for_attn }, pfx + ".qk.out", "",
                "GGML_OP_MUL_MAT (kq-" + std::to_string(L) + ")",
                "kq-" + std::to_string(L),
                static_cast<int>(nh)
            }, { nh, seq_len, seq_len }, "Attention Logits");

            add_node({
                pfx + ".scale_op", "scale", "Scale 1/√d", "attention", L,
                { pfx + ".qk.out" }, pfx + ".scale.out", "",
                "GGML_OP_SCALE (1/sqrt(head_dim))", "",
                static_cast<int>(nh)
            }, { nh, seq_len, seq_len }, "Scaled Scores");

            add_node({
                pfx + ".mask_op", "causal_mask", "Causal mask", "attention", L,
                { pfx + ".scale.out" }, pfx + ".mask.out", "",
                "GGML_OP_DIAG_MASK_INF (causal)", "",
                static_cast<int>(nh)
            }, { nh, seq_len, seq_len }, "Masked Scores");

            add_node({
                pfx + ".softmax_op", "softmax", "Attention softmax", "attention", L,
                { pfx + ".mask.out" }, pfx + ".attn_w.out", "",
                "GGML_OP_SOFT_MAX (kq_soft_max-" + std::to_string(L) + ")",
                "kq_soft_max-" + std::to_string(L),
                static_cast<int>(nh)
            }, { nh, seq_len, seq_len }, "Attention Weights");

            add_node({
                pfx + ".av_op", "weighted_values", "A · V", "attention", L,
                { pfx + ".attn_w.out", v_for_attn }, pfx + ".av.out", "",
                cfg.flash_attn ? "GGML_OP_FLASH_ATTN_EXT" : ("GGML_OP_MUL_MAT (kqv-" + std::to_string(L) + ")"),
                "kqv-" + std::to_string(L),
                static_cast<int>(nh)
            }, { nh, seq_len, hd }, "Head Context");

            add_node({
                pfx + ".concat_op", "concat_heads", "Concat heads", "attention", L,
                { pfx + ".av.out" }, pfx + ".concat.out", "",
                "Merge attention heads", "",
                static_cast<int>(nh), static_cast<int>(hd)
            }, { seq_len, q_dim }, "Merged Heads");

            add_node({
                pfx + ".o_proj", "linear", "Attn output", "attention", L,
                { pfx + ".concat.out" }, pfx + ".o_proj.out", wo,
                "GGML_OP_MUL_MAT (kqv_out-" + std::to_string(L) + ")",
                "kqv_out-" + std::to_string(L)
            }, { seq_len, hidden }, "Attn Out");

            add_node({
                pfx + ".attn_res_op", "residual_add", "Residual add", "attention", L,
                { cur_tensor, pfx + ".o_proj.out" }, pfx + ".attn_res.out", "",
                "GGML_OP_ADD (ffn_inp-" + std::to_string(L) + ")",
                "ffn_inp-" + std::to_string(L)
            }, { seq_len, hidden }, "Post-Attn Residual");

            attn_res_node = pfx + ".attn_res_op";
            attn_res_tensor = pfx + ".attn_res.out";
        }

        // FFN / MoE block
        const std::string w_ffn_norm = "param.blk." + std::to_string(L) + ".ffn_norm.weight";
        add_param(w_ffn_norm, "Pre-FFN Norm Weight", { hidden });
        add_node({
            pfx + ".pre_ffn", "rmsnorm", "Pre-FFN RMSNorm", "mlp", L,
            { attn_res_tensor }, pfx + ".pre_ffn.out", w_ffn_norm,
            "GGML_OP_RMS_NORM (ffn_norm-" + std::to_string(L) + ")",
            "ffn_norm-" + std::to_string(L)
        }, { seq_len, hidden }, "FFN Norm Out");

        std::string ffn_out_tensor;
        if (layer_has_moe) {
            const int64_t n_exp = 8;
            const int64_t k_exp = 2;
            const std::string w_r = "param.blk." + std::to_string(L) + ".ffn_gate_inp.weight";
            add_param(w_r, "MoE Router Gate", { n_exp, hidden });
            add_node({
                pfx + ".moe_router", "linear", "MoE router", "mlp", L,
                { pfx + ".pre_ffn.out" }, pfx + ".moe_logits.out", w_r,
                "GGML_OP_MUL_MAT (ffn_moe_logits-" + std::to_string(L) + ")",
                "ffn_moe_logits-" + std::to_string(L)
            }, { seq_len, n_exp }, "Router Logits");

            add_node({
                pfx + ".topk_op", "topk", "Top-K routing", "mlp", L,
                { pfx + ".moe_logits.out" }, pfx + ".moe_topk.out", "",
                "GGML_OP_ARGSORT (ffn_moe_topk-" + std::to_string(L) + ")",
                "ffn_moe_topk-" + std::to_string(L),
                0, 0, 0, static_cast<int>(k_exp)
            }, { seq_len, k_exp }, "Selected Experts");

            add_node({
                pfx + ".experts_op", "moe_experts", "MoE experts", "mlp", L,
                { pfx + ".pre_ffn.out", pfx + ".moe_topk.out" }, pfx + ".moe.out", "",
                "GGML_OP_MUL_MAT_ID (ffn_moe_out-" + std::to_string(L) + ")",
                "ffn_moe_out-" + std::to_string(L)
            }, { seq_len, hidden }, "MoE Output");
            ffn_out_tensor = pfx + ".moe.out";
        } else {
            const std::string wg = "param.blk." + std::to_string(L) + ".ffn_gate.weight";
            const std::string wu = "param.blk." + std::to_string(L) + ".ffn_up.weight";
            const std::string wd = "param.blk." + std::to_string(L) + ".ffn_down.weight";
            add_param(wg, "FFN Gate Weight", { ffn_dim, hidden });
            add_param(wu, "FFN Up Weight", { ffn_dim, hidden });
            add_param(wd, "FFN Down Weight", { hidden, ffn_dim });

            add_node({
                pfx + ".gate_proj", "linear", "Gate projection", "mlp", L,
                { pfx + ".pre_ffn.out" }, pfx + ".ffn_gate.out", wg,
                "GGML_OP_MUL_MAT (ffn_gate-" + std::to_string(L) + ")",
                "ffn_gate-" + std::to_string(L)
            }, { seq_len, ffn_dim }, "FFN Gate");

            add_node({
                pfx + ".up_proj", "linear", "Up projection", "mlp", L,
                { pfx + ".pre_ffn.out" }, pfx + ".ffn_up.out", wu,
                "GGML_OP_MUL_MAT (ffn_up-" + std::to_string(L) + ")",
                "ffn_up-" + std::to_string(L)
            }, { seq_len, ffn_dim }, "FFN Up");

            add_node({
                pfx + ".silu_op", "silu", "SiLU", "mlp", L,
                { pfx + ".ffn_gate.out" }, pfx + ".ffn_act.out", "",
                "GGML_OP_UNARY_SILU (ffn_silu-" + std::to_string(L) + ")",
                "ffn_silu-" + std::to_string(L)
            }, { seq_len, ffn_dim }, "FFN Activated");

            add_node({
                pfx + ".mul_op", "multiply", "Gate × Up", "mlp", L,
                { pfx + ".ffn_act.out", pfx + ".ffn_up.out" }, pfx + ".ffn_mul.out", "",
                "GGML_OP_MUL (ffn_par-" + std::to_string(L) + ")",
                "ffn_par-" + std::to_string(L)
            }, { seq_len, ffn_dim }, "FFN Gated");

            add_node({
                pfx + ".down_proj", "linear", "Down projection", "mlp", L,
                { pfx + ".ffn_mul.out" }, pfx + ".ffn_down.out", wd,
                "GGML_OP_MUL_MAT (ffn_out-" + std::to_string(L) + ")",
                "ffn_out-" + std::to_string(L)
            }, { seq_len, hidden }, "FFN Down");
            ffn_out_tensor = pfx + ".ffn_down.out";
        }

        add_node({
            pfx + ".ffn_res_op", "residual_add", "Residual add", "mlp", L,
            { attn_res_tensor, ffn_out_tensor }, pfx + ".l_out", "",
            "GGML_OP_ADD (l_out-" + std::to_string(L) + ")",
            "l_out-" + std::to_string(L)
        }, { seq_len, hidden }, "Layer Output");

        prev_residual_node = pfx + ".ffn_res_op";
        prev_residual_tensor = pfx + ".l_out";

        // Map all non-representative layers with the same rep to these node IDs
        for (const auto & kv : layer_to_rep_layer) {
            if (kv.second == L && kv.first != L) {
                const std::string sfx = "-" + std::to_string(kv.first);
                ggml_to_node_id["attn_norm" + sfx] = pfx + ".pre_attn";
                ggml_to_node_id["Qcur" + sfx] = pfx + ".q_proj";
                ggml_to_node_id["Kcur" + sfx] = pfx + ".k_proj";
                ggml_to_node_id["Vcur" + sfx] = pfx + ".v_proj";
                ggml_to_node_id["kq" + sfx] = pfx + ".qk_dot";
                ggml_to_node_id["kq_soft_max" + sfx] = pfx + ".softmax_op";
                ggml_to_node_id["kqv" + sfx] = pfx + ".av_op";
                ggml_to_node_id["kqv_out" + sfx] = pfx + ".o_proj";
                ggml_to_node_id["ffn_inp" + sfx] = pfx + ".attn_res_op";
                ggml_to_node_id["ffn_norm" + sfx] = pfx + ".pre_ffn";
                ggml_to_node_id["ffn_moe_topk" + sfx] = pfx + ".topk_op";
                ggml_to_node_id["ffn_moe_out" + sfx] = pfx + ".experts_op";
                ggml_to_node_id["ffn_out" + sfx] = layer_has_moe ? (pfx + ".experts_op") : (pfx + ".down_proj");
                ggml_to_node_id["l_out" + sfx] = pfx + ".ffn_res_op";
            }
        }
    }

    // Output section: final RMSNorm + LM Head
    {
        tensors["param.output_norm.weight"] = { "param.output_norm.weight", "Final Norm Weight", { hidden }, "f32", "parameter" };
        tensors["param.output.weight"] = { "param.output.weight", "LM Head Weight", { v_size, hidden }, "f16", "parameter" };
        tensors["final.norm.out"] = { "final.norm.out", "Final Normalized Hidden", { seq_len, hidden }, "f32", "activation" };
        tensors["final.logits"] = { "final.logits", "Vocabulary Logits", { seq_len, v_size }, "f32", "activation" };

        SkeletonNode fn;
        fn.id = "final.norm";
        fn.op = "rmsnorm";
        fn.label = "Final RMSNorm";
        fn.section = "output";
        fn.layer = -1;
        fn.inputs = { prev_residual_tensor };
        fn.output = "final.norm.out";
        fn.weight_tensor = "param.output_norm.weight";
        fn.operation_desc = "GGML_OP_RMS_NORM (result_norm)";
        nodes.push_back(fn);
        edges.push_back({ prev_residual_node, fn.id, prev_residual_tensor, "data" });
        ggml_to_node_id["result_norm"] = fn.id;

        SkeletonNode lm;
        lm.id = "final.lm_head";
        lm.op = "linear";
        lm.label = "LM head";
        lm.section = "output";
        lm.layer = -1;
        lm.inputs = { "final.norm.out" };
        lm.output = "final.logits";
        lm.weight_tensor = "param.output.weight";
        lm.operation_desc = "GGML_OP_MUL_MAT (result_output)";
        nodes.push_back(lm);
        edges.push_back({ fn.id, lm.id, "final.norm.out", "data" });
        ggml_to_node_id["result_output"] = lm.id;
    }

    // Build consistent `card_lines` and `layer_map_title` matching built-in & HF skeletons
    std::string line1 = std::to_string(n_layers) + " layers · " + std::to_string(nh) + " Q / " +
                        std::to_string(nkv) + " KV heads (dim " + std::to_string(hd) + ")";
    std::string line2 = "hidden " + std::to_string(hidden) + " · " +
                        (any_moe ? "MoE routed FFN" : (any_ssm ? "Selective SSM" : ("FFN " + std::to_string(detected_ffn_dim)))) +
                        " · vocab " + std::to_string(v_size);
    std::string line3 = "context " + std::to_string(max_pos) + " · live ggml_cgraph instrumentation";

    // Serialize normalized llm-dataflow-skeleton JSON
    std::ostringstream oss;
    oss << "{"
        << "\"schema_version\":\"0.1.0\","
        << "\"format\":\"llm-dataflow-skeleton\","
        << "\"mode\":\"structure\","
        << "\"model\":{"
        << "\"id\":" << json_str(sanitize_id(model_name)) << ","
        << "\"name\":" << json_str(model_name) << ","
        << "\"architecture\":" << json_str(architecture) << ","
        << "\"source\":\"ggml_cgraph\","
        << "\"layer_mode\":" << json_str(n_layers <= 6 ? "full" : "representative") << ","
        << "\"layer_map_title\":" << json_str(std::to_string(n_layers) + "-layer forward order") << ","
        << "\"card_lines\":[" << json_str(line1) << "," << json_str(line2) << "," << json_str(line3) << "],"
        << "\"config\":{"
        << "\"model_type\":" << json_str(architecture) << ","
        << "\"hidden_size\":" << hidden << ","
        << "\"intermediate_size\":" << detected_ffn_dim << ","
        << "\"num_hidden_layers\":" << n_layers << ","
        << "\"num_attention_heads\":" << nh << ","
        << "\"num_key_value_heads\":" << nkv << ","
        << "\"head_dim\":" << hd << ","
        << "\"max_position_embeddings\":" << max_pos << ","
        << "\"vocab_size\":" << v_size
        << "},\"layer_labels\":{";

    for (size_t i = 0; i < rep_layers.size(); ++i) {
        if (i > 0) oss << ",";
        int L = rep_layers[i];
        std::string lbl = "L" + std::to_string(L + 1) +
            (layer_is_moe[L] ? " · MoE" : " · Dense") +
            "\n" + (layer_attn_type[L] == "ssm" ? "Mamba SSM" : "Full Attention");
        oss << json_str(std::to_string(L)) << ":" << json_str(lbl);
    }
    oss << "},\"layer_details\":{";
    for (size_t i = 0; i < rep_layers.size(); ++i) {
        if (i > 0) oss << ",";
        int L = rep_layers[i];
        oss << json_str(std::to_string(L))
            << ":{\"attention\":" << json_str(layer_attn_type[L])
            << ",\"kv\":\"none\""
            << ",\"dense\":" << (!layer_is_moe[L] ? "true" : "false")
            << ",\"engram\":false}";
    }
    oss << "},\"layer_schedule\":[";
    for (int l = 0; l < n_layers; ++l) {
        if (l > 0) oss << ",";
        oss << "{\"layer\":" << l
            << ",\"attention\":" << json_str(layer_attn_type[l])
            << ",\"kv\":\"none\""
            << ",\"dense\":" << (!layer_is_moe[l] ? "true" : "false")
            << ",\"engram\":false}";
    }
    oss << "]},\"input\":{\"tokens\":[0,0,0,0,0,0,0,0],\"sequence_length\":" << seq_len
        << ",\"batch_size\":1},\"graph\":{\"nodes\":[";

    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto & n = nodes[i];
        if (i > 0) oss << ",";
        oss << "{\"id\":" << json_str(n.id)
            << ",\"op\":" << json_str(n.op)
            << ",\"label\":" << json_str(n.label)
            << ",\"section\":" << json_str(n.section)
            << ",\"layer\":" << n.layer
            << ",\"inputs\":[";
        for (size_t j = 0; j < n.inputs.size(); ++j) {
            if (j > 0) oss << ",";
            oss << json_str(n.inputs[j]);
        }
        oss << "],\"output\":" << json_str(n.output) << ",\"attrs\":{";
        bool has_attr = false;
        auto comma = [&]() {
            if (has_attr) oss << ",";
            has_attr = true;
        };
        if (!n.weight_tensor.empty()) {
            comma();
            oss << "\"weight\":" << json_str(n.weight_tensor);
        }
        if (n.heads > 0) {
            comma();
            oss << "\"heads\":" << n.heads;
        }
        if (n.head_dim > 0) {
            comma();
            oss << "\"head_dim\":" << n.head_dim;
        }
        if (n.groups > 0) {
            comma();
            oss << "\"groups\":" << n.groups;
        }
        if (n.top_k > 0) {
            comma();
            oss << "\"top_k\":" << n.top_k;
        }
        if (!n.operation_desc.empty()) {
            comma();
            oss << "\"operation\":" << json_str(n.operation_desc);
        }
        oss << "}}";
    }

    oss << "],\"edges\":[";
    for (size_t i = 0; i < edges.size(); ++i) {
        const auto & e = edges[i];
        if (i > 0) oss << ",";
        oss << "{\"from\":" << json_str(e.from)
            << ",\"to\":" << json_str(e.to)
            << ",\"tensor\":" << json_str(e.tensor)
            << ",\"kind\":" << json_str(e.kind) << "}";
    }

    oss << "]},\"tensors\":{";
    bool first_t = true;
    for (const auto & kv : tensors) {
        const auto & t = kv.second;
        if (!first_t) oss << ",";
        first_t = false;
        oss << json_str(t.id) << ":{\"id\":" << json_str(t.id)
            << ",\"label\":" << json_str(t.label)
            << ",\"shape\":[";
        for (size_t j = 0; j < t.shape.size(); ++j) {
            if (j > 0) oss << ",";
            oss << t.shape[j];
        }
        oss << "],\"dtype\":" << json_str(t.dtype)
            << ",\"role\":" << json_str(t.role) << "}";
    }
    oss << "}}";

    graph_json = oss.str();
}

// ---------------------------------------------------------------------------
// llama.cpp `cb_eval` hook
// ---------------------------------------------------------------------------

static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * bridge = static_cast<LlamaBridge *>(user_data);
    if (!bridge || !t) return true;

    if (bridge->eval_mode == EvalMode::IDLE) {
        return true;
    }

    // ask == true asks whether we want to inspect this tensor after evaluation
    if (ask) {
        return true;
    }

    const std::string tname = (t->name[0] != '\0') ? std::string(t->name) : "";

    // Capture output_norm & lm_head weight handles for Logit Lens
    if (tname == "result_norm" && t->src[1]) {
        bridge->t_output_norm_w = t->src[1];
        if (bridge->output_norm_w_f32.empty()) {
            read_tensor_floats(t->src[1], bridge->output_norm_w_f32, static_cast<size_t>(bridge->n_embd));
        }
    } else if (tname == "result_output" && t->src[0]) {
        bridge->t_lm_head_w = t->src[0];
    }

    if (bridge->eval_mode == EvalMode::CAPTURE_GRAPH) {
        if (is_layout_op(t->op) && t->src[0]) {
            bridge->layout_alias[t] = t->src[0];
        }
        if (!bridge->captured_index.count(t)) {
            CapturedOp cop;
            cop.ptr = t;
            cop.raw_name = tname;
            cop.op = t->op;
            if (t->op == GGML_OP_UNARY) {
                cop.unary_op = static_cast<int>(ggml_get_unary_op(t));
            }
            cop.dtype = t->type;
            cop.n_dims = ggml_n_dims(t);
            for (int d = 0; d < 4; ++d) cop.ne[d] = t->ne[d];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s]) cop.srcs.push_back(t->src[s]);
            }
            cop.layer = parse_layer_from_name(tname);
            bridge->captured_index[t] = bridge->captured_ops.size();
            bridge->captured_ops.push_back(std::move(cop));
        }
        return true;
    }

    if (bridge->eval_mode == EvalMode::INFER_STREAM) {
        auto it = bridge->ggml_to_node_id.find(tname);
        if (it == bridge->ggml_to_node_id.end()) {
            return true;
        }
        const std::string & node_id = it->second;
        int layer_idx = parse_layer_from_name(tname);
        if (layer_idx < 0) {
            layer_idx = (tname == "result_norm" || tname == "result_output")
                ? std::max(0, bridge->n_layers - 1)
                : 0;
        }

        TensorSnapshot snap;
        snap.node_id = node_id;
        snap.token_pos = bridge->active_token_pos;
        snap.shape = ggml_shape_to_viz(t);
        snap.dtype = ggml_type_name(t->type);

        std::vector<float> vals;
        if (read_tensor_floats(t, vals, 65536)) {
            compute_tensor_stats(vals, snap);

            // MoE expert indices extraction from ffn_moe_topk-*
            if (starts_with(tname, "ffn_moe_topk")) {
                size_t k = std::min<size_t>(vals.size(), 8);
                for (size_t i = 0; i < k; ++i) {
                    int eid = static_cast<int>(std::lround(vals[i]));
                    if (eid >= 0) {
                        snap.active_experts.push_back({ eid, 1.0f / static_cast<float>(k) });
                    }
                }
            }

            // Explicit attention weights from kq_soft_max-* (when --no-flash-attn)
            if (starts_with(tname, "kq_soft_max") && !bridge->cfg.flash_attn) {
                const size_t n_toks = bridge->active_tokens.size();
                if (n_toks > 0 && t->ne[0] >= static_cast<int64_t>(n_toks)) {
                    // Take head 0, last query row
                    const int64_t row_stride = t->ne[0];
                    const size_t row_offset = static_cast<size_t>(
                        std::min<int64_t>(bridge->active_token_pos, t->ne[1] - 1) * row_stride
                    );
                    if (row_offset + n_toks <= vals.size()) {
                        snap.attn_tokens.reserve(n_toks);
                        snap.attn_scores.reserve(n_toks);
                        for (size_t i = 0; i < n_toks; ++i) {
                            snap.attn_tokens.push_back(bridge->active_tokens[i].text);
                            snap.attn_scores.push_back(vals[row_offset + i]);
                        }
                    }
                }
            }
        }

        // Update persistent tensor cache for GET /tensor?node=<id>&token=<pos>
        {
            std::lock_guard<std::mutex> lk(bridge->cache_mutex);
            bridge->tensor_cache[node_id] = snap;
        }
        bridge->pending_layer_stats[layer_idx][node_id] = std::move(snap);

        // When a transformer layer finishes (`l_out-N`), stream its SSE `layer` event + Logit Lens
        if (starts_with(tname, "l_out-") && layer_idx >= 0) {
            std::vector<LogitEntry> ll;
            if (bridge->stream_logit_lens) {
                ll = bridge->compute_logit_lens(t, layer_idx);
            }
            bridge->emit_layer_sse(layer_idx, ll);
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Minimal POSIX HTTP/1.1 + SSE server
// ---------------------------------------------------------------------------

const char * kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type\r\n"
    "Access-Control-Allow-Private-Network: true\r\n";

void send_all(int fd, const std::string & data) {
    const char * p = data.data();
    size_t rem = data.size();
    while (rem > 0) {
        ssize_t n = ::send(fd, p, rem, MSG_NOSIGNAL);
        if (n <= 0) break;
        p += n;
        rem -= static_cast<size_t>(n);
    }
}

void send_http_json(int fd, int status, const char * reason, const std::string & body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << kCorsHeaders
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Cache-Control: no-store\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_all(fd, oss.str());
}

void send_http_options(int fd) {
    std::ostringstream oss;
    oss << "HTTP/1.1 204 No Content\r\n"
        << kCorsHeaders
        << "Content-Length: 0\r\n"
        << "Connection: close\r\n\r\n";
    send_all(fd, oss.str());
}

std::string serialize_tensor_snapshot(const TensorSnapshot & s, const std::vector<LogitEntry> * top_tokens = nullptr) {
    std::ostringstream oss;
    oss << "{\"ok\":true"
        << ",\"node_id\":" << json_str(s.node_id)
        << ",\"token_pos\":" << s.token_pos
        << ",\"shape\":[";
    for (size_t i = 0; i < s.shape.size(); ++i) {
        if (i > 0) oss << ",";
        oss << s.shape[i];
    }
    oss << "],\"dtype\":" << json_str(s.dtype)
        << ",\"rms\":" << json_num(s.rms)
        << ",\"min\":" << json_num(s.min_val)
        << ",\"max\":" << json_num(s.max_val)
        << ",\"mean\":" << json_num(s.mean)
        << ",\"sparsity\":" << json_num(s.sparsity)
        << ",\"sample_values\":[";
    for (size_t i = 0; i < s.sample_values.size(); ++i) {
        if (i > 0) oss << ",";
        oss << json_num(s.sample_values[i]);
    }
    oss << "]";

    if (!s.active_experts.empty()) {
        oss << ",\"active_experts\":[";
        for (size_t i = 0; i < s.active_experts.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{\"id\":" << s.active_experts[i].id
                << ",\"weight\":" << json_num(s.active_experts[i].weight) << "}";
        }
        oss << "]";
    }

    if (!s.attn_scores.empty() && s.attn_tokens.size() == s.attn_scores.size()) {
        oss << ",\"attn_weights\":{\"tokens\":[";
        for (size_t i = 0; i < s.attn_tokens.size(); ++i) {
            if (i > 0) oss << ",";
            oss << json_str(s.attn_tokens[i]);
        }
        oss << "],\"scores\":[";
        for (size_t i = 0; i < s.attn_scores.size(); ++i) {
            if (i > 0) oss << ",";
            oss << json_num(s.attn_scores[i]);
        }
        oss << "]}";
    }

    if (top_tokens && !top_tokens->empty()) {
        oss << ",\"top_tokens\":[";
        for (size_t i = 0; i < top_tokens->size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{\"id\":" << (*top_tokens)[i].id
                << ",\"token\":" << json_str((*top_tokens)[i].token)
                << ",\"prob\":" << json_num((*top_tokens)[i].prob)
                << ",\"logit\":" << json_num((*top_tokens)[i].logit) << "}";
        }
        oss << "]";
    }

    oss << "}";
    return oss.str();
}

void handle_infer_request(int fd, LlamaBridge & bridge, const std::string & req_body) {
    std::string prompt = "The quick brown fox";
    int max_tokens = 1;
    bool want_logit_lens = true;

    json_get_string(req_body, "prompt", prompt);
    json_get_int(req_body, "max_tokens", max_tokens);
    json_get_bool(req_body, "logit_lens", want_logit_lens);
    if (prompt.empty()) prompt = "The quick brown fox";
    max_tokens = std::max(1, std::min(max_tokens, 64));

    std::lock_guard<std::mutex> exec_lock(bridge.exec_mutex);

    // Send SSE headers
    std::ostringstream hdr;
    hdr << "HTTP/1.1 200 OK\r\n"
        << kCorsHeaders
        << "Content-Type: text/event-stream; charset=utf-8\r\n"
        << "Cache-Control: no-cache\r\n"
        << "X-Accel-Buffering: no\r\n"
        << "Connection: close\r\n\r\n";
    send_all(fd, hdr.str());

    // Clear KV cache for a fresh prompt run
    llama_memory_clear(llama_get_memory(bridge.ctx), true);

    std::vector<TokenInfo> tokens = bridge.tokenize(prompt);
    if (tokens.empty()) {
        tokens.push_back({ llama_vocab_bos(bridge.vocab), "<bos>", 0 });
    }

    // Emit `event: tokens`
    {
        std::ostringstream tok_json;
        tok_json << "{\"tokens\":[";
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i > 0) tok_json << ",";
            tok_json << "{\"id\":" << tokens[i].id
                     << ",\"text\":" << json_str(tokens[i].text)
                     << ",\"pos\":" << tokens[i].pos << "}";
        }
        tok_json << "]}";
        bridge.stream_fd = fd;
        bridge.send_sse_event("tokens", tok_json.str());
    }

    std::vector<llama_token> batch_toks;
    batch_toks.reserve(tokens.size());
    for (const auto & tk : tokens) batch_toks.push_back(tk.id);

    std::string generated_text;
    bridge.stream_logit_lens = want_logit_lens;

    for (int step = 0; step < max_tokens; ++step) {
        bridge.active_tokens = tokens;
        bridge.active_token_pos = static_cast<int>(tokens.size()) - 1;
        bridge.pending_layer_stats.clear();
        bridge.emitted_layers.clear();
        bridge.eval_mode = EvalMode::INFER_STREAM;

        llama_batch batch = llama_batch_get_one(
            batch_toks.data(),
            static_cast<int32_t>(batch_toks.size())
        );

        int rc = llama_decode(bridge.ctx, batch);
        bridge.eval_mode = EvalMode::IDLE;

        if (rc != 0) {
            bridge.send_sse_event("error", "{\"error\":\"llama_decode failed\"}");
            break;
        }

        // Flush any layers that did not match `l_out-N` naming (e.g. non-standard architectures)
        const float * final_logits = llama_get_logits_ith(bridge.ctx, -1);
        std::vector<LogitEntry> top_probs = bridge.top_k_from_logits(final_logits, bridge.vocab_size, 20);
        std::vector<LogitEntry> lens_top5 = top_probs.size() > 5
            ? std::vector<LogitEntry>(top_probs.begin(), top_probs.begin() + 5)
            : top_probs;
        for (int l = 0; l < bridge.n_layers; ++l) {
            if (!bridge.emitted_layers.count(l)) {
                bridge.emit_layer_sse(l, l == bridge.n_layers - 1 ? lens_top5 : std::vector<LogitEntry>{});
            }
        }
        {
            std::lock_guard<std::mutex> lk(bridge.cache_mutex);
            bridge.last_top_probs = top_probs;
        }

        // Greedy argmax next token
        llama_token next_id = 0;
        if (final_logits && bridge.vocab_size > 0) {
            float best = final_logits[0];
            for (int i = 1; i < bridge.vocab_size; ++i) {
                if (final_logits[i] > best) {
                    best = final_logits[i];
                    next_id = static_cast<llama_token>(i);
                }
            }
        }

        TokenInfo gen;
        gen.id = next_id;
        gen.text = bridge.token_piece(next_id);
        gen.pos = static_cast<int>(tokens.size());
        tokens.push_back(gen);
        generated_text += gen.text;

        std::ostringstream gen_json;
        gen_json << "{\"token\":{\"id\":" << gen.id
                 << ",\"text\":" << json_str(gen.text)
                 << ",\"pos\":" << gen.pos
                 << "},\"top_probs\":[";
        for (size_t i = 0; i < top_probs.size(); ++i) {
            if (i > 0) gen_json << ",";
            gen_json << "{\"id\":" << top_probs[i].id
                     << ",\"token\":" << json_str(top_probs[i].token)
                     << ",\"prob\":" << json_num(top_probs[i].prob)
                     << ",\"logit\":" << json_num(top_probs[i].logit) << "}";
        }
        gen_json << "]}";
        bridge.send_sse_event("generated", gen_json.str());

        if (llama_vocab_is_eog(bridge.vocab, next_id)) {
            break;
        }
        batch_toks = { next_id };
    }

    {
        std::lock_guard<std::mutex> lk(bridge.cache_mutex);
        bridge.last_tokens = tokens;
    }

    std::ostringstream done_json;
    done_json << "{\"ok\":true"
              << ",\"total_tokens\":" << tokens.size()
              << ",\"generated_text\":" << json_str(generated_text) << "}";
    bridge.send_sse_event("done", done_json.str());
    bridge.stream_fd = -1;
}

void handle_client(int fd, LlamaBridge & bridge) {
    // Read HTTP request headers + body
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_length = 0;

    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                // Parse Content-Length (case-insensitive)
                std::string hdrs = raw.substr(0, header_end);
                std::istringstream hss(hdrs);
                std::string line;
                while (std::getline(hss, line)) {
                    if (contains_ci(line, "content-length:")) {
                        auto colon = line.find(':');
                        if (colon != std::string::npos) {
                            content_length = static_cast<size_t>(std::strtoul(line.c_str() + colon + 1, nullptr, 10));
                        }
                    }
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length) {
            break;
        }
        if (raw.size() > 1024 * 1024) break;
    }

    if (raw.empty() || header_end == std::string::npos) {
        return;
    }

    std::string req_line = raw.substr(0, raw.find("\r\n"));
    std::istringstream rls(req_line);
    std::string method, target, version;
    rls >> method >> target >> version;

    std::string path = target;
    std::string query;
    auto qpos = target.find('?');
    if (qpos != std::string::npos) {
        path = target.substr(0, qpos);
        query = target.substr(qpos + 1);
    }

    std::string body = raw.substr(header_end + 4, content_length);

    if (method == "OPTIONS") {
        send_http_options(fd);
        return;
    }

    if (method == "GET" && path == "/health") {
        std::ostringstream oss;
        oss << "{\"ok\":true"
            << ",\"mode\":\"llama.cpp\""
            << ",\"model_name\":" << json_str(bridge.model_name)
            << ",\"architecture\":" << json_str(bridge.architecture)
            << ",\"n_layers\":" << bridge.n_layers
            << ",\"n_ctx\":" << bridge.cfg.n_ctx
            << ",\"flash_attn\":" << (bridge.cfg.flash_attn ? "true" : "false")
            << ",\"source\":\"ggml_cgraph\"}";
        send_http_json(fd, 200, "OK", oss.str());
        return;
    }

    if (method == "GET" && path == "/graph") {
        send_http_json(fd, 200, "OK", bridge.graph_json);
        return;
    }

    if (method == "GET" && path == "/tensor") {
        auto params = parse_query(query);
        auto nit = params.find("node");
        if (nit == params.end() || nit->second.empty()) {
            send_http_json(fd, 400, "Bad Request", "{\"ok\":false,\"error\":\"Missing query parameter 'node'\"}");
            return;
        }
        int token_pos = 0;
        auto tit = params.find("token");
        if (tit != params.end() && !tit->second.empty()) {
            token_pos = std::atoi(tit->second.c_str());
        }

        std::lock_guard<std::mutex> lk(bridge.cache_mutex);
        const bool is_output_node =
            starts_with(nit->second, "final.") ||
            starts_with(nit->second, "output.") ||
            contains_ci(nit->second, "lm_head") ||
            contains_ci(nit->second, "logits") ||
            contains_ci(nit->second, "softcap");
        auto cit = bridge.tensor_cache.find(nit->second);
        if (cit == bridge.tensor_cache.end()) {
            send_http_json(
                fd, 404, "Not Found",
                "{\"ok\":false,\"error\":" + json_str("No captured activation for node '" + nit->second + "'. Run POST /infer first.") + "}"
            );
            return;
        }
        TensorSnapshot copy = cit->second;
        copy.token_pos = token_pos;
        send_http_json(
            fd, 200, "OK",
            serialize_tensor_snapshot(copy, is_output_node ? &bridge.last_top_probs : nullptr)
        );
        return;
    }

    if (method == "POST" && path == "/infer") {
        handle_infer_request(fd, bridge, body);
        return;
    }

    send_http_json(fd, 404, "Not Found", "{\"ok\":false,\"error\":\"Not found\"}");
}

void print_usage(const char * prog) {
    std::cerr
        << "Usage: " << prog << " --model <path.gguf> [options]\n"
        << "Options:\n"
        << "  --model <path>         Path to GGUF model file (required)\n"
        << "  --host <addr>          Bind address (default: 127.0.0.1)\n"
        << "  --port <port>          HTTP port (default: 8081)\n"
        << "  --ctx <tokens>         Context window size (default: 2048)\n"
        << "  --n-gpu-layers <N>     GPU layers to offload (default: 0)\n"
        << "  --no-flash-attn        Disable FlashAttention for attention weight inspection (default)\n"
        << "  --flash-attn           Enable FlashAttention\n";
}

} // namespace

int main(int argc, char ** argv) {
    BridgeConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--model" || arg == "-m") && i + 1 < argc) {
            cfg.model_path = argv[++i];
        } else if (arg == "--host" && i + 1 < argc) {
            cfg.host = argv[++i];
        } else if ((arg == "--port" || arg == "-p") && i + 1 < argc) {
            cfg.port = std::atoi(argv[++i]);
        } else if ((arg == "--ctx" || arg == "-c") && i + 1 < argc) {
            cfg.n_ctx = std::atoi(argv[++i]);
        } else if ((arg == "--n-gpu-layers" || arg == "-ngl") && i + 1 < argc) {
            cfg.n_gpu_layers = std::atoi(argv[++i]);
        } else if (arg == "--no-flash-attn") {
            cfg.flash_attn = false;
        } else if (arg == "--flash-attn") {
            cfg.flash_attn = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (cfg.model_path.empty()) {
        std::cerr << "Error: --model <path.gguf> is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    std::signal(SIGINT, handle_sigint);
    std::signal(SIGTERM, handle_sigint);
    std::signal(SIGPIPE, SIG_IGN);

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg.n_gpu_layers;

    llama_model * model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!model) {
        std::cerr << "Error: failed to load GGUF model: " << cfg.model_path << "\n";
        llama_backend_free();
        return 1;
    }

    LlamaBridge bridge;
    bridge.cfg = cfg;
    bridge.model = model;
    bridge.vocab = llama_model_get_vocab(model);
    bridge.n_layers = llama_model_n_layer(model);
    bridge.n_embd = llama_model_n_embd(model);
    bridge.n_head = llama_model_n_head(model);
    bridge.n_head_kv = llama_model_n_head_kv(model);
    bridge.n_ctx_train = llama_model_n_ctx_train(model);
    bridge.vocab_size = llama_vocab_n_tokens(bridge.vocab);

    char meta_buf[256] = {};
    if (llama_model_meta_val_str(model, "general.name", meta_buf, sizeof(meta_buf)) > 0) {
        bridge.model_name = meta_buf;
    } else {
        llama_model_desc(model, meta_buf, sizeof(meta_buf));
        bridge.model_name = meta_buf;
    }
    if (llama_model_meta_val_str(model, "general.architecture", meta_buf, sizeof(meta_buf)) > 0) {
        bridge.architecture = meta_buf;
    } else {
        bridge.architecture = "llama";
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(cfg.n_ctx);
    cparams.cb_eval = eval_callback;
    cparams.cb_eval_user_data = &bridge;
#ifdef LLAMA_FLASH_ATTN_TYPE_DISABLED
    cparams.flash_attn_type = cfg.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
#else
    cparams.flash_attn = cfg.flash_attn;
#endif

    bridge.ctx = llama_init_from_model(model, cparams);
    if (!bridge.ctx) {
        std::cerr << "Error: failed to initialize llama_context.\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Warm-up pass to capture the live ggml_cgraph topology via cb_eval
    {
        std::vector<TokenInfo> warmup_toks = bridge.tokenize("The quick brown fox");
        std::vector<llama_token> ids;
        for (const auto & tk : warmup_toks) ids.push_back(tk.id);
        if (ids.empty()) ids.push_back(llama_vocab_bos(bridge.vocab));

        bridge.eval_mode = EvalMode::CAPTURE_GRAPH;
        llama_batch batch = llama_batch_get_one(ids.data(), static_cast<int32_t>(ids.size()));
        if (llama_decode(bridge.ctx, batch) != 0) {
            std::cerr << "Warning: warm-up llama_decode returned non-zero; building fallback skeleton.\n";
        }
        bridge.eval_mode = EvalMode::IDLE;
        bridge.build_skeleton_from_captured_ops();
        llama_memory_clear(llama_get_memory(bridge.ctx), true);
    }

    // Create TCP listener socket
    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::perror("socket");
        llama_free(bridge.ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        std::cerr << "Error: invalid bind address: " << cfg.host << "\n";
        ::close(srv_fd);
        llama_free(bridge.ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (::bind(srv_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv_fd);
        llama_free(bridge.ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (::listen(srv_fd, 16) < 0) {
        std::perror("listen");
        ::close(srv_fd);
        llama_free(bridge.ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::cout << "[llama-viz-bridge] loaded '" << bridge.model_name
              << "' (" << bridge.architecture << ", " << bridge.n_layers
              << " layers, flash_attn=" << (cfg.flash_attn ? "on" : "off") << ")\n"
              << "[llama-viz-bridge] listening on http://" << cfg.host << ":" << cfg.port << std::endl;

    while (g_running.load()) {
        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr *>(&client_addr), &client_len);
        if (cfd < 0) {
            if (!g_running.load()) break;
            continue;
        }
        handle_client(cfd, bridge);
        ::close(cfd);
    }

    ::close(srv_fd);
    llama_free(bridge.ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
