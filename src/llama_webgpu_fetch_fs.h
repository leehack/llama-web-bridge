#pragma once

#include <cstdint>

namespace llamadart_webgpu {

int create_shared_fetch_file(
    const char * path, const char * model_url, uint32_t chunk_size);

// Remote-fetch cancellation. A load is cancelled when the shared cancel word,
// which any thread may raise, is at least the load's token. Tokens only grow
// and nothing lowers the word, so a stale cancel never cancels a later load.
// All of these are no-ops on a core built without pthreads.
int32_t begin_remote_fetch_cancel();
void enter_remote_fetch_load();
void leave_remote_fetch_load();
bool remote_fetch_cancelled();
void cancel_active_remote_fetch();

}  // namespace llamadart_webgpu
