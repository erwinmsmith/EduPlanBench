// Integer planning for one-use teaching opportunities.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;
using N = __uint128_t;
using Order = vector<int>;
constexpr int K = 11;
int bit(int j) { return 1 << j; }
int low(int mask) { return __builtin_ctz(mask); }
string digits(N v) { return (v >= 10 ? digits(v / 10) : "") + char('0' + v % 10); }
struct Entry {
    N cost;
    int pick;
};
struct Arc {
    int to;
    N weight;
    bool valid;
};
struct Move {
    vector<Arc> arcs;
    N regret = 0;
};
struct State {
    int used, errors;
    N value = 0, near = 0;
    int pick = -1, local = -1;
    array<Move, K> moves;
};
struct Solver {
    int n, full, parents[K], batch[K], before[K], restricted = 0, flag[K], w[K][2];
    bool joint;
    vector<N> mass, yes, no;
    vector<int> seen;
    vector<State> states;
    unordered_map<int, int> ids;
    Order fixed, priority, layout;
    N incumbent;
    unordered_map<uint64_t, Entry> memo;
    Solver() {
        int objective;
        cin >> n >> objective;
        if (!cin || n < 1 || n > K || (objective != 0 && objective != 1))
            throw invalid_argument("header");
        joint = objective;
        full = bit(n) - 1;
        for (int j = 0; j < n; j++) {
            cin >> w[j][0] >> w[j][1] >> batch[j] >> parents[j] >> flag[j];
            if (!cin || w[j][0] < 0 || w[j][1] < 0 || w[j][0] > INT32_MAX - w[j][1] ||
                w[j][0] + w[j][1] == 0 || batch[j] < 1 || batch[j] > full ||
                !(batch[j] & bit(j)) || parents[j] < 0 || parents[j] > full ||
                (parents[j] & bit(j)) || flag[j] < 0 || flag[j] > 1)
                throw invalid_argument("case");
            layout.push_back(j);
        }
        mass.assign(full + 1, 1);
        yes = no = mass;
        seen.assign(full + 1, 0);
        for (int l = 1; l <= full; l++) {
            int j = low(l), r = l ^ bit(j), den = w[j][0] + w[j][1];
            if (mass[r] > (N(-1) / (n + 1)) / den)
                throw overflow_error("counts");
            mass[l] = mass[r] * den;
            no[l] = no[r] * w[j][0];
            yes[l] = yes[r] * w[j][1];
            seen[l] = seen[r] | batch[j];
        }
        // Priority projections insert high-degree items first, independently of the marks.
        stable_sort(layout.begin(), layout.end(), [&](int i, int j) {
            return __builtin_popcount(batch[i]) > __builtin_popcount(batch[j]);
        });
        states.reserve(1 << n);
    }
    bool valid(int u, int j, bool failed) const {
        int supplied = u & parents[j];
        return failed || flag[j] ? supplied == 0 : supplied == parents[j];
    }
    template <class F> void outcomes(int u, int errors, int j, F f) const {
        int v = u | bit(j), fresh = seen[v] ^ seen[u];
        for (int good = fresh;; good = (good - 1) & fresh) {
            int missed = fresh ^ good, all = errors | missed;
            f(v, all & ~bit(j), no[missed] * yes[good], valid(u, j, all & bit(j)));
            if (!good)
                break;
        }
    }
    static int key(int u, int e) { return (u << K) | e; }
    N combine(N next, N z, bool ok) const {
        return joint ? (ok ? next : 0) : (ok ? next + z : next);
    }
    int solve(int u, int e) {
        int k = key(u, e);
        auto it = ids.find(k);
        if (it != ids.end())
            return it->second;
        State s{};
        s.used = u;
        s.errors = e;
        if (u == full)
            s.value = s.near = joint;
        N immediate = 0;
        for (int l = full ^ u; l; l &= l - 1) {
            int j = low(l);
            N score = 0, near = 0, g = 0;
            outcomes(u, e, j, [&](int v, int a, N weight, bool ok) {
                int child = solve(v, a);
                s.moves[j].arcs.push_back({child, weight, ok});
                N z = mass[full ^ seen[v]];
                g += weight * z * ok;
                score += weight * combine(states[child].value, z, ok);
                near += weight * combine(states[child].near, z, ok);
            });
            s.moves[j].regret = score;
            if (s.pick < 0 || score > s.value) {
                s.pick = j;
                s.value = score;
            }
            if (s.local < 0 || g > immediate || (g == immediate && near > s.near)) {
                s.local = j;
                s.near = near;
                immediate = g;
            }
        }
        for (int l = full ^ u; l; l &= l - 1) {
            auto &r = s.moves[low(l)].regret;
            r = s.value - r;
        }
        int id = states.size();
        ids.emplace(k, id);
        states.push_back(std::move(s));
        return id;
    }
    N bestFixed() {
        vector<N> best(full + 1);
        best[full] = joint;
        vector<int> choice(full + 1, -1);
        for (int u = full - 1; u >= 0; u--) {
            for (int l = full ^ u; l; l &= l - 1) {
                int j = low(l), v = u | bit(j);
                N z = w[j][0] * valid(u, j, true) + w[j][1] * valid(u, j, false);
                N score = joint ? z * best[v] : mass[bit(j)] * best[v] + z * mass[full ^ v];
                if (choice[u] < 0 || score > best[u]) {
                    choice[u] = j;
                    best[u] = score;
                }
            }
        }
        for (int u = 0; u != full; u |= bit(choice[u]))
            fixed.push_back(choice[u]);
        return best[0];
    }
    int project(int left, int queue, int j) const {
        if (!(restricted & bit(j)))
            return queue;
        if (queue & bit(j)) {
            if (queue & before[j])
                return -1;
            return (left & restricted) ^ bit(j);
        }
        return queue | (left & before[j]);
    }
    N loss(int id, int queue, N cap, bool render = false) {
        const auto &s = states[id];
        int left = full ^ s.used;
        if (!left)
            return 0;
        if (!render && !queue && __builtin_popcount(left & restricted) <= 2)
            return 0;
        uint64_t code = (uint64_t(id) << K) | queue;
        auto it = memo.find(code);
        if (it != memo.end())
            return it->second.cost;
        N best = cap + 1;
        int pick = -1;
        for (int l = left; l && best;) {
            int j = l == left ? s.pick : low(l);
            l ^= bit(j);
            int q = project(left, queue, j);
            if (q < 0)
                continue;
            const auto &m = s.moves[j];
            N d = m.regret;
            if (d >= best)
                continue;
            for (auto &a : m.arcs) {
                if (!a.weight || (joint && !a.valid))
                    continue;
                N bound = (best - 1 - d) / a.weight;
                N extra = loss(a.to, q, bound, render);
                if (extra > bound) {
                    d = best;
                    break;
                }
                d += extra * a.weight;
            }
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
            before[j] = restricted;
            restricted |= bit(j);
        }
    }
    void enumerate(int root, const Order &p) {
        if (!incumbent)
            return;
        int j = p.size();
        if (j > 2) {
            constrain(p);
            N d = loss(root, 0, incumbent - 1);
            if (d >= incumbent)
                return;
            if (j == n) {
                incumbent = d;
                priority = p;
                return;
            }
        }
        for (int i = j; i >= 0 && incumbent; i--) {
            auto o = p;
            o.insert(o.begin() + i, layout[j]);
            enumerate(root, o);
        }
    }
    void tree(int id, int queue, int mode) {
        const auto &s = states[id];
        int left = full ^ s.used;
        if (!left)
            return;
        int j = mode == 1 ? s.local : s.pick, q = 0;
        if (mode == 2) {
            auto it = memo.find((uint64_t(id) << K) | queue);
            if (it != memo.end())
                j = it->second.pick;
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
        for (auto &a : s.moves[j].arcs)
            tree(a.to, q, mode);
    }
    void run(bool partial) {
        int root = solve(0, 0);
        auto &s = states[root];
        cout << digits(mass[full]) << ' ' << digits(s.value) << ' ';
        if (partial) {
            tree(root, 0, 0);
            cout << '\n';
            return;
        }
        N f = bestFixed();
        priority = fixed;
        constrain(priority);
        incumbent = loss(root, 0, s.value - f);
        enumerate(root, {});
        constrain(priority);
        if (loss(root, 0, incumbent, true) != incumbent)
            throw logic_error("loss");
        cout << digits(s.near) << ' ' << digits(s.value - incumbent) << ' ' << digits(f)
             << ' ';
        for (int j : fixed)
            cout << char('a' + j);
        cout << ' ';
        for (int j : priority)
            cout << char('a' + j);
        for (int i = 0; i < 3; i++) {
            cout << ' ';
            tree(root, 0, i);
        }
        cout << '\n';
    }
};
int main(int argc, char **argv) {
    bool partial = argc == 2 && string(argv[1]) == "--adaptive";
    if (argc != 1 && !partial)
        return 2;
    Solver s;
    s.run(partial);
}
