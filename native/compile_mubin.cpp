#include <mtrtc.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.mu> <output.mubin> [extra_opts...]\n", argv[0]);
        return 1;
    }
    std::ifstream ifs(argv[1]);
    if (!ifs) {
        fprintf(stderr, "ERROR: cannot open %s\n", argv[1]);
        return 1;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string src = ss.str();

    mtrtcProgram prog;
    mtrtcResult r = mtrtcCreateProgram(&prog, src.c_str(), argv[1], 0, nullptr, nullptr);
    if (r != MTRTC_SUCCESS) {
        fprintf(stderr, "ERROR: mtrtcCreateProgram failed: %s\n", mtrtcGetErrorString(r));
        return 2;
    }

    std::vector<const char*> opts;
    opts.push_back("--gpu-architecture=mp_31");
    for (int i = 3; i < argc; ++i) opts.push_back(argv[i]);

    r = mtrtcCompileProgram(prog, (int)opts.size(), opts.data());
    size_t log_sz = 0;
    mtrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) {
        std::vector<char> log_buf(log_sz);
        mtrtcGetProgramLog(prog, log_buf.data());
        fprintf(stderr, "%s\n", log_buf.data());
    }
    if (r != MTRTC_SUCCESS) {
        fprintf(stderr, "ERROR: mtrtcCompileProgram failed: %s\n", mtrtcGetErrorString(r));
        mtrtcDestroyProgram(&prog);
        return 3;
    }

    size_t fsz = 0;
    r = mtrtcGetFatBinSize(prog, &fsz);
    if (r != MTRTC_SUCCESS || fsz == 0) {
        fprintf(stderr, "ERROR: mtrtcGetFatBinSize failed (rc=%d, sz=%zu)\n", (int)r, fsz);
        mtrtcDestroyProgram(&prog);
        return 4;
    }
    std::vector<char> fb(fsz);
    r = mtrtcGetFatBin(prog, fb.data());
    if (r != MTRTC_SUCCESS) {
        fprintf(stderr, "ERROR: mtrtcGetFatBin failed: %s\n", mtrtcGetErrorString(r));
        mtrtcDestroyProgram(&prog);
        return 5;
    }

    std::ofstream ofs(argv[2], std::ios::binary);
    ofs.write(fb.data(), (std::streamsize)fsz);
    if (!ofs) {
        fprintf(stderr, "ERROR: failed writing %s\n", argv[2]);
        mtrtcDestroyProgram(&prog);
        return 6;
    }
    fprintf(stderr, "[compile_mubin] Compiled %s -> %s (%zu bytes, mp_31)\n", argv[1], argv[2], fsz);
    mtrtcDestroyProgram(&prog);
    return 0;
}
