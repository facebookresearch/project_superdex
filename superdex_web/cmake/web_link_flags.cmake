# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The WebAssembly binaries' linker flags. Meta's Buck build links them with the same ones.

# Every WebAssembly binary.
set(SUPERDEX_WEB_LINKER_FLAGS
    -sALLOW_MEMORY_GROWTH=1
    -sSTACK_SIZE=8388608 # 8 MB
    --profiling-funcs
)

# scene_bench_node: one .js for node, with the .wasm embedded and the host file system.
set(SUPERDEX_WEB_NODE_LINKER_FLAGS
    # A function declared with the wrong type fails the link instead of trapping when called.
    -Wl,--fatal-warnings
    -sENVIRONMENT=node
    -sNODERAWFS=1
    -sEXIT_RUNTIME=1
    -sSINGLE_FILE=1
)

# The browser runtime: a createSuperDexViewer module factory and its .wasm, for a page's main thread
# or a worker.
set(SUPERDEX_WEB_VIEWER_LINKER_FLAGS
    -sENVIRONMENT=web,worker
    -sMODULARIZE=1
    -sEXPORT_NAME=createSuperDexViewer
    -sDYNAMIC_EXECUTION=0
    -sFULL_ES3=1
    # The host writes the scenes' assets into the in-memory file system.
    -sFORCE_FILESYSTEM=1
    # FS and ccall for the host; UTF8ToString for the viewer's EM_ASM blocks.
    -sEXPORTED_RUNTIME_METHODS=FS,ccall,UTF8ToString
)
