# Wasm core build identity

[`preflightCore().buildIdentity`](api.md#preflightcore) identifies the
compiled llama.cpp core. [`getStateIdentity()`](api.md#getstateidentity)
returns the same string as `runtimeBuild`, along with the session version and
context parameters used by state save and load.

## Format

```text
llama-web-bridge-build/1;owner=<commit>[+dirty.<digest>];llama.cpp=<commit>[+dirty.<digest>];ggml=<tree>;patches=<digest>|none;config=<config>;compiler=emcc-<version>;target=<wasm32|wasm64>,<threaded|single>;backends=cpu,webgpu;options=<digest>
```

| Field | Value |
| --- | --- |
| `owner` | Bridge checkout commit. The optional dirty digest covers uncommitted changes to tracked files. |
| `llama.cpp` | Upstream checkout commit and optional dirty digest. |
| `ggml` | Git tree for `ggml/` in the upstream commit. |
| `patches` | Digest of the source produced by applied bridge patches, or `none`. |
| `config` | CMake build configuration, such as `Release`. |
| `compiler` | Emscripten version from the active compiler. |
| `target` | Wasm memory width and threading mode. |
| `backends` | Compiled ggml backends. |
| `options` | Digest of the core's memory, threading and stack settings and CMake compiler and linker flags. |

Digests use the first 16 hex digits of SHA-256. Field values contain only
letters, digits, periods, underscores, plus signs, commas and hyphens. The
identity carries no build path, hostname, username, or timestamp. The build
stamps it on every invocation so commits and tracked edits after CMake
configuration are reflected in the core.

## Compatibility

A matching non-empty identity means the builds agree on the named inputs.
A state file also requires a matching model and compatible context settings.
Untracked inputs and the device used at runtime are outside the build identity.

The core returns an empty string when either source tree is unavailable as a
git checkout or git cannot resolve the source. Treat an empty string as
unidentified. The candidate workflow checks each of its four chat core
variants for a clean embedded identity matching the bridge commit, upstream
commit, compiler, and variant before it stages the artifact.
