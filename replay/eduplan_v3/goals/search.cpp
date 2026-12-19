// Maximize cumulative delivered needs (= a policy-independent constant minus waiting).
// State: discussed examples, revealed errors, and (in loss) deferred FIFO contents.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using N = __uint128_t;
using Order = vector<int>;
constexpr int K = 11;
int bit(int i) { return 1 << i; }
int low(int x) { return __builtin_ctz(x); }
string digits(N v) { return (v >= 10 ? digits(v / 10) : "") + char('0' + v % 10); }
struct Entry {
    N cost;
    int action;
};
struct Node {
    N value = 0, local = 0;
    int pick = -1, near = -1, ready = 0;
};
struct Search {
    int n, full, w[K][2], batch[K], prior[K], restricted = 0;
    vector<pair<int, int>> goals;
    vector<N> c, yes, no, weighted;
    vector<int> visible;
    unordered_map<int, Node> dp;
    unordered_map<uint64_t, Entry> memo;
    Order priority, order;
    N incumbent;
    // Optional retrospective audit. No sampled combinations of marks.
    unordered_map<int, int> empirical;
    void read_papers() {
        int rows;
        cin >> rows;
        if (!cin || rows < 1)
            throw invalid_argument("rows");
        for (int r = 0; r < rows; r++) {
            int errors;
            cin >> errors;
            if (!cin || errors < 0 || errors > full)
                throw invalid_argument("paper");
            for (int u = 0; u <= full; u++)
                ++empirical[key(u, errors & visible[u])];
        }
    }
    N remaining(int u, int gaps) const {
        if (empirical.empty())
            return c[full ^ visible[u]];
        return empirical.at(key(u, gaps));
    }
    Search() {
        cin >> n;
        if (!cin || n < 1 || n > K)
            throw invalid_argument("size");
        full = bit(n) - 1;
        for (int j = 0; j < n; j++) {
            cin >> w[j][0] >> w[j][1] >> batch[j];
            if (!cin || w[j][0] < 0 || w[j][1] < 0 || w[j][0] > INT32_MAX - w[j][1] ||
                w[j][0] + w[j][1] == 0 || batch[j] < 0 || batch[j] > full ||
                !(batch[j] & bit(j)))
                throw invalid_argument("counts");
        }
        int count;
        cin >> count;
        if (!cin || count < 1 || count > full)
            throw invalid_argument("goal count");
        for (int j = 0; j < count; j++) {
            int x, y;
            cin >> x >> y;
            if (!cin || x < 1 || x > full || (y != 0 && y != 1))
                throw invalid_argument("goal");
            goals.emplace_back(x, y);
        }
        c.assign(full + 1, 1);
        yes = no = c;
        visible.assign(full + 1, 0);
        weighted.assign(full + 1, 0);
        for (int l = 1; l <= full; l++) {
            int j = low(l), rest = l ^ bit(j), den = w[j][0] + w[j][1];
            if (c[rest] > (N(-1) / (n * goals.size() + 1)) / den)
                throw overflow_error("mass");
            c[l] = c[rest] * den;
            yes[l] = yes[rest] * w[j][1];
            no[l] = no[rest] * w[j][0];
            visible[l] = visible[rest] | batch[j];
        }
    }
    int ready(int used, int gaps) const {
        int done = 0;
        for (auto [m, h] : goals)
            if ((m & used) == m && (h || (m & gaps)))
                done++;
        return done;
    }
    int key(int used, int gaps) const { return (used << K) | gaps; }
    template <class F> void children(int u, int gaps, int j, F f) const {
        int v = u | bit(j), newset = visible[v] ^ visible[u], others = newset, base = gaps;
        for (int good = others;; good = (good - 1) & others) {
            int missed = others ^ good;
            if (!empirical.empty() && !empirical.count(key(v, base | missed))) {
                if (!good)
                    break;
                continue;
            }
            N w = empirical.empty() ? no[missed] * yes[others ^ missed] : 1;
            if (!f(v, base | missed, w) || !good)
                break;
        }
    }
    Node solve(int u, int gaps) {
        int id = key(u, gaps);
        auto pos = dp.find(id);
        if (pos != dp.end())
            return pos->second;
        Node v;
        v.ready = ready(u, gaps);
        N prefix = empirical.empty() ? no[gaps] * yes[visible[u] ^ gaps] : 1;
        weighted[u] += prefix * remaining(u, gaps) * v.ready;
        N immediate = 0;
        for (int l = full ^ u; l; l &= l - 1) {
            int j = low(l);
            N best = 0, m = 0, g = 0;
            children(u, gaps, j, [&](int a, int b, N w) {
                auto q = solve(a, b);
                g += w * (q.ready * remaining(a, b));
                best += w * q.value;
                m += w * q.local;
                return true;
            });
            best += g;
            m += g;
            if (v.pick < 0 || best > v.value) {
                v.pick = j;
                v.value = best;
            }
            if (v.near < 0 || g > immediate || (g == immediate && m > v.local)) {
                v.near = j;
                v.local = m;
                immediate = g;
            }
        }
        dp.emplace(id, v);
        return v;
    }
    N bestFixed() {
        vector<N> best(full + 1);
        vector<int> pick(full + 1, -1);
        for (int used = full - 1; used >= 0; used--) {
            for (int l = full ^ used; l; l &= l - 1) {
                int j = low(l), t = used | bit(j);
                N v = weighted[t] + best[t];
                if (pick[used] < 0 || v > best[used]) {
                    best[used] = v;
                    pick[used] = j;
                }
            }
        }
        for (int u = 0; u != full; u |= bit(pick[u]))
            order.push_back(pick[u]);
        return best[0];
    }
    int project(int left, int queue, int j) const {
        if (!(restricted & bit(j)))
            return queue;
        if (queue & bit(j)) {
            if (queue & prior[j])
                return -1;
            return (left & restricted) ^ bit(j);
        }
        return queue | (left & prior[j]);
    }
    // Minimum loss against unrestricted adaptation, or a value above cap.
    // Traverse the unrestricted choice first. Cache only exact optima.
    N loss(int u, int gaps, int queue, N cap, bool render = false) {
        int left = full ^ u;
        if (!left)
            return 0;
        if (!render && !queue && __builtin_popcount(left & restricted) <= 2)
            return 0;
        uint64_t code = (uint64_t(key(u, gaps)) << K) | queue;
        auto it = memo.find(code);
        if (it != memo.end())
            return it->second.cost;
        auto val = dp.at(key(u, gaps));
        N best = cap + 1;
        int pick = -1;
        for (int l = left; l && best;) {
            int j = l == left ? val.pick : low(l);
            l ^= bit(j);
            int q = project(left, queue, j);
            if (q < 0)
                continue;
            N score = 0;
            children(u, gaps, j, [&](int a, int b, N w) {
                auto child = dp.at(key(a, b));
                score += w * (child.value + child.ready * remaining(a, b));
                return true;
            });
            N d = val.value - score;
            if (d >= best)
                continue;
            children(u, gaps, j, [&](int a, int b, N w) {
                if (!w)
                    return true;
                N bound = (best - 1 - d) / w;
                N extra = loss(a, b, q, bound, render);
                if (extra > bound) {
                    d = best;
                    return false;
                }
                d += extra * w;
                return true;
            });
            if (d < best) {
                best = d;
                pick = j;
            }
        }
        if (pick >= 0)
            memo.emplace(code, Entry{best, pick});
        return best;
    }
    void constrain(const Order &p) {
        memo.clear();
        restricted = 0;
        for (int j : p) {
            prior[j] = restricted;
            restricted |= bit(j);
        }
    }
    // Restrict only items inserted so far. Projecting a full FIFO schedule
    // onto this subsequence is feasible, so its minimum loss is a lower bound.
    void enumerate(const Order &p) {
        if (!incumbent)
            return;
        int j = p.size();
        if (j > 2) {
            constrain(p);
            N d = loss(0, 0, 0, incumbent - 1);
            if (d >= incumbent)
                return;
            if (j == n) {
                incumbent = d;
                priority = p;
                return;
            }
        }
        for (int i = j; i >= 0; i--) {
            auto o = p;
            o.insert(o.begin() + i, j);
            enumerate(o);
        }
    }
    void tree(int u, int gaps, int queue, int mode) {
        int left = full ^ u;
        if (!left)
            return;
        auto v = dp.at(key(u, gaps));
        int j = mode == 1 ? v.near : v.pick, q = 0;
        if (mode == 2) {
            auto it = memo.find((uint64_t(key(u, gaps)) << K) | queue);
            if (it != memo.end())
                j = it->second.action;
            else {
                int rest = left == queue ? left : left & ~queue;
                for (int i : priority)
                    if (rest & bit(i)) {
                        j = i;
                        break;
                    }
            }
            q = project(left, queue, j);
            if (q < 0)
                throw logic_error("queue");
        }
        cout << char('a' + j);
        children(u, gaps, j, [&](int a, int b, N) {
            tree(a, b, q, mode);
            return true;
        });
    }
    void run(bool partial) {
        Node v = solve(0, 0);
        if (partial) {
            cout << digits(remaining(0, 0)) << ' ' << digits(v.value) << ' ';
            tree(0, 0, 0, 0);
            cout << '\n';
            return;
        }
        N f = bestFixed();
        priority = order;
        constrain(priority);
        incumbent = loss(0, 0, 0, v.value - f);
        enumerate({});
        constrain(priority);
        if (loss(0, 0, 0, incumbent, true) != incumbent)
            throw logic_error("loss");
        cout << digits(remaining(0, 0)) << ' ' << digits(v.value) << ' ' << digits(v.local)
             << ' ' << digits(v.value - incumbent) << ' ' << digits(f) << ' ';
        for (int j : order)
            cout << char('a' + j);
        cout << ' ';
        for (int j : priority)
            cout << char('a' + j);
        for (int k = 0; k < 3; k++) {
            cout << ' ';
            tree(0, 0, 0, k);
        }
        cout << '\n';
    }
};
int main(int argc, char **argv) {
    bool partial = argc == 2 && string(argv[1]) == "--adaptive";
    bool observed = argc == 2 && string(argv[1]) == "--observed";
    if (argc != 1 && !partial && !observed)
        return 2;
    Search s;
    if (observed)
        s.read_papers();
    s.run(partial);
}
