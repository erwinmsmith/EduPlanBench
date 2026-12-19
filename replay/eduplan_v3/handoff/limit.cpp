// Retrospective upper bound with a prewritten pedagogical origin for each item.
// The oracle may inspect the whole paper, choose any order and resume any strand.
#include <algorithm>
#include <iostream>
#include <vector>
using namespace std;
constexpr int K = 11;
int bit(int j) { return 1 << j; }
struct Bound {
    int n, count, full;
    int back[K], roots = 0, origin[K];
    vector<int> rules[K], options[K], papers;
    int best = 0;
    // Each live target has only one possible primary origin. For a fixed paper
    // this makes subtrees of different roots disjoint, even allowing alternatives.
    int depth(int i, int frontier) {
        int v = 0;
        for (int j = 0; j < n; j++) {
            if (!(frontier & bit(j)) || origin[j] != i)
                continue;
            v = max(v, 1 + depth(j, frontier ^ bit(j)));
        }
        return v;
    }
    int total() {
        int result = 0;
        for (int p : papers) {
            int frontier = p & ~roots;
            for (int j = 0; j < n; j++)
                if (frontier & bit(j)) {
                    int i = origin[j];
                    bool ok = false;
                    if (i >= 0) {
                        if (p & bit(i)) {
                            for (int m : rules[j])
                                if ((m & bit(i)) && (p & m) == m)
                                    ok = true;
                        } else
                            ok = (back[i] & bit(j));
                    }
                    if (!ok)
                        frontier ^= bit(j);
                }
            result += __builtin_popcount(p & roots);
            for (int start = (full ^ p) | (p & roots); start; start &= start - 1)
                result += depth(__builtin_ctz(start), frontier);
        }
        return result;
    }
    void enumerate(int j) {
        if (j == n) {
            best = max(best, total());
            return;
        }
        for (int i : options[j]) {
            origin[j] = i;
            enumerate(j + 1);
        }
    }
    void run() {
        cin >> n >> count;
        if (!cin || n < 1 || n > K || count < 1)
            throw invalid_argument("size");
        full = bit(n) - 1;
        for (int j = 0; j < n; j++) {
            int m;
            cin >> back[j] >> m;
            if (!cin || m < 0)
                throw invalid_argument("rules");
            for (int k = 0; k < m; k++) {
                int x;
                cin >> x;
                if (!x)
                    roots |= bit(j);
                rules[j].push_back(x);
            }
        }
        for (int i = 0; i < count; i++) {
            int p;
            cin >> p;
            if (!cin || p < 0 || p > full)
                throw invalid_argument("paper");
            papers.push_back(p);
        }
        for (int j = 0; j < n; j++) {
            int possible = 0;
            for (int x : rules[j])
                possible |= x;
            for (int i = 0; i < n; i++)
                if (back[i] & bit(j))
                    possible |= bit(i);
            // Choosing a historical rule dominates a live source here. Its
            // correct answers are free starts and never consume another root.
            if (!possible || (roots & bit(j)))
                options[j].push_back(-1);
            else
                for (int x = possible; x; x &= x - 1)
                    options[j].push_back(__builtin_ctz(x));
        }
        enumerate(0);
        cout << best << "\n";
    }
};
int main() {
    Bound solver;
    solver.run();
}
