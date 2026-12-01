// ConversationCache::longest_shared (STRATA_CACHE_DIVERGE, LEADS.md Part X X12, QuinnData 80aa020223 / 33f58886e8, MIT): the longest token
// prefix a prompt shares with any parked conversation's live ids, whatever its checkpoints.  CPU only.
#include "strata/core/conversation_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool value, const char* what) {
    ++checks;
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
SavedConversation image(std::vector<int32_t> ids, bool cvec = false) {
    SavedConversation s;
    s.live.ids = std::move(ids);
    s.live.gdn.resize(64, 7);
    s.cvec = cvec;
    return s;
}
}  // namespace

int main() {
    ConversationCache cache(1u << 20, 4);
    check(cache.longest_shared(std::vector<int32_t>{1, 2, 3}, false) == 0, "an empty cache shares nothing");
    check(cache.put(image({1, 2, 3, 4, 5, 6})), "park the first conversation");
    check(cache.put(image({1, 2, 9, 9, 9, 9, 9, 9})), "park a second one that branches after 2 tokens");
    check(cache.put(image({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, true)), "park a third one made with a control vector");
    // the longest of the shared prefixes, entry by entry
    check(cache.longest_shared(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 77}, false) == 6, "the whole first conversation is shared");
    check(cache.longest_shared(std::vector<int32_t>{1, 2, 3, 4, 77}, false) == 4, "the prompt leaves the first conversation after 4 tokens");
    check(cache.longest_shared(std::vector<int32_t>{1, 2, 9, 9, 8}, false) == 4, "the second conversation is the longer match");
    check(cache.longest_shared(std::vector<int32_t>{5, 5, 5}, false) == 0, "no shared first token");
    check(cache.longest_shared(std::vector<int32_t>{1, 2, 3}, false) == 3, "a prompt shorter than the entry: its own length");
    check(cache.longest_shared(std::vector<int32_t>{}, false) == 0, "an empty prompt");
    // the control-vector flag separates the entries as best() does
    check(cache.longest_shared(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, false) == 6, "cvec entries do not count for a plain prompt");
    check(cache.longest_shared(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, true) == 10, "and the other way round");
    // the match is on the live ids, the same number as the cache's best() walks
    const auto m = cache.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, {}, false);
    check(m.serial != 0, "best() finds the first conversation");
    std::printf("cache_diverge_test: %d checks passed\n", checks);
    return 0;
}
