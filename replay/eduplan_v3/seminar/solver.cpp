// Exact finite-horizon planner for empirical item marginals.
// Input consists only of a graph and historical frequency counts.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using N = __uint128_t;
using Order = vector<int>;
constexpr int K = 11;
constexpr N INF = N(-1);
string decimal(N v) {
    if (v < 10)
        return string(1, char('0' + v));
    return decimal(v / 10) + char('0' + v % 10);
}
int bit(int i) { return 1 << i; }
int low(int mask) { return __builtin_ctz(mask); }

struct Node {
    N value = INF, myopic = 0;
    int good = 0;
    int pick = -1, local = -1;
};

struct Solver {
    int n, full, states, freeLinks;
    int w[K][2], pow3[K], back[K], prior[K];
    vector<int> forward[K];
    vector<Node> nodes;
    vector<N> products;
    vector<array<N, K + 1>> fixed;
    vector<int> step;
    int first(int id, int j, int y) const {
        return (id / (n + 1) + pow3[j] * (1 + y)) * (n + 1) + j;
    }
    Solver() {
        cin >> n >> freeLinks;
        if (!cin || n < 1 || n > K)
            throw runtime_error("unsupported agenda size");
        full = bit(n) - 1;
        states = 1;
        for (int i = 0; i < n; i++) {
            pow3[i] = states;
            states *= 3;
            int m;
            cin >> w[i][0] >> w[i][1] >> back[i] >> m;
            if (!cin || w[i][0] < 0 || w[i][1] < 0 || w[i][0] > 1000000 ||
                w[i][1] > 1000000 || w[i][0] + w[i][1] <= 0 || m < 0)
                throw runtime_error("invalid counts");
            for (int j = 0; j < m; j++) {
                int x;
                cin >> x;
                if (!cin)
                    throw runtime_error("invalid graph");
                forward[i].push_back(x);
            }
        }
        products.assign(full + 1, 1);
        for (int l = 1; l <= full; l++) {
            int j = low(l);
            auto a = products[l ^ bit(j)];
            int c = w[j][0] + w[j][1];
            if (a > (INF / (n + 1)) / c)
                throw overflow_error("empirical frequency product");
            products[l] = a * c;
        }
        nodes.resize(states * (n + 1));
    }
    N pull(int id, int left, int j) {
        return ((nodes[id].good & bit(j)) ? w[j][1] * products[left ^ bit(j)] : 0);
    }
    N expected(int id, int left, int j) {
        N v = pull(id, left, j);
        for (int y = 0; y < 2; y++)
            v += w[j][y] * nodes[first(id, j, y)].value;
        return v;
    }
    void solve(int id, int left, int passed) {
        Node &s = nodes[id];
        if (s.value != INF)
            return;
        s.value = 0;
        if (!left)
            return;
        int last = id % (n + 1), focus = last == n ? 0 : bit(last);
        if (freeLinks) {
            for (int errors = full ^ (left | passed); errors; errors &= errors - 1)
                s.good |= back[low(errors)] & left;
        } else if (focus && !(passed & focus))
            s.good = back[last] & left;
        N immediate = 0;
        for (int l = left; l; l &= l - 1) {
            int i = low(l);
            for (int mask : forward[i]) {
                if ((freeLinks || !focus || (mask & focus)) && (mask & passed) == mask)
                    s.good |= bit(i);
            }
            N gain = pull(id, left, i);
            N now = gain, local = gain;
            for (int y = 0; y < 2; y++) {
                int q = first(id, i, y);
                solve(q, left ^ bit(i), passed | (y << i));
                now += w[i][y] * nodes[q].value;
                local += w[i][y] * nodes[q].myopic;
            }
            if (s.pick < 0 || now > s.value) {
                s.value = now;
                s.pick = i;
            }
            if (s.local < 0 || gain > immediate || (gain == immediate && local > s.myopic)) {
                immediate = gain;
                s.myopic = local;
                s.local = i;
            }
        }
    }
    // Evaluate any fixed priority by integrating the already returned grades.
    N fixedValue(int used, int last) {
        if (used == full)
            return 0;
        int key = used * (n + 1) + last;
        if (step[key] >= 0)
            return fixed[used][last];
        N score[K] = {};
        for (int p = used;; p = (p - 1) & used) {
            N mult = 1;
            int code = 0;
            for (int b = used; b; b &= b - 1) {
                int j = low(b), y = !!(p & bit(j));
                mult *= w[j][y];
                code += (1 + y) * pow3[j];
            }
            int id = code * (n + 1) + last;
            for (int l = nodes[id].good; l; l &= l - 1) {
                int i = low(l);
                score[i] += mult * pull(id, full ^ used, i);
            }
            if (!p)
                break;
        }
        N best = 0;
        for (int l = full ^ used; l; l &= l - 1) {
            int i = low(l);
            N v = score[i] + fixedValue(used | bit(i), i);
            if (step[key] < 0 || v > best) {
                best = v;
                step[key] = i;
            }
        }
        fixed[used][last] = best;
        return best;
    }
    struct Entry {
        N loss;
        int action;
    };
    unordered_map<uint64_t, Entry> memo;
    int restricted;
    int project(int left, int queue, int j) const {
        if (!(restricted & bit(j)))
            return queue;
        if (queue & bit(j)) {
            if (prior[j] & queue)
                return -1;
            return (left & restricted) ^ bit(j);
        }
        return queue | (left & prior[j]);
    }
    // Bellman deficits for a specified subsequence. Unspecified cases are free.
    // A returned deficit above the cap is a bound and is not cached as exact.
    N loss(int id, int left, int queue, N cap, bool render = false) {
        if (!left)
            return 0;
        if (!render && (!queue && __builtin_popcount(left & restricted) <= 2))
            return 0;
        uint64_t key = (uint64_t(id) << K) | queue;
        auto prev = memo.find(key);
        if (prev != memo.end())
            return prev->second.loss;
        N best = cap + 1;
        int choice = -1;
        int preferred = nodes[id].pick;
        for (int l = left; l;) {
            int i = l == left ? preferred : low(l);
            l ^= bit(i);
            int next = project(left, queue, i);
            if (next < 0)
                continue;
            N v = nodes[id].value - expected(id, left, i);
            if (v >= best)
                continue;
            int y = w[i][1] > w[i][0];
            for (int a = 0; a < 2 && v < best; a++, y ^= 1) {
                auto count = w[i][y];
                if (!count)
                    continue;
                N bound = (best - 1 - v) / count;
                N extra = loss(first(id, i, y), left ^ bit(i), next, bound, render);
                if (extra > bound) {
                    v = best;
                    break;
                }
                v += extra * count;
            }
            if (v < best) {
                best = v;
                choice = i;
            }
            if (!best)
                break;
        }
        if (choice >= 0)
            memo.emplace(key, Entry{best, choice});
        return best;
    }
    void bind(const Order &order) {
        memo.clear();
        restricted = 0;
        for (int j : order) {
            prior[j] = restricted;
            restricted |= bit(j);
        }
    }
    N incumbent;
    Order priority;
    void search(const Order &order) {
        if (!incumbent)
            return;
        if (order.size() > 2) {
            bind(order);
            N v = loss(n, full, 0, incumbent - 1);
            if (v >= incumbent)
                return;
            if (int(order.size()) == n) {
                incumbent = v;
                priority = order;
                return;
            }
        }
        int j = order.size();
        for (int i = j; i >= 0; i--) {
            Order o = order;
            o.insert(o.begin() + i, j);
            search(o);
        }
    }
    void tree(int id, int left, int queue, int mode) {
        if (!left)
            return;
        int j = mode == 0 ? nodes[id].pick : nodes[id].local;
        int next = 0;
        if (mode == 2) {
            uint64_t key = (uint64_t(id) << K) | queue;
            auto entry = memo.find(key);
            if (entry == memo.end()) {
                // Zero-mass branch. Follow the remaining legal priority.
                for (int i : priority)
                    if ((left & ~queue) & bit(i)) {
                        j = i;
                        break;
                    }
                if (left == queue)
                    for (int i : priority)
                        if (left & bit(i)) {
                            j = i;
                            break;
                        }
            } else
                j = entry->second.action;
            next = project(left, queue, j);
            if (next < 0)
                throw runtime_error("illegal deferral");
        }
        cout << char('a' + j);
        for (int y = 0; y < 2; y++)
            tree(first(id, j, y), left ^ bit(j), next, mode);
    }
    void run() {
        solve(n, full, 0);
        fixed.resize(full + 1);
        step.assign((full + 1) * (n + 1), -1);
        N f = fixedValue(0, n);
        for (int used = 0, last = n; used != full;) {
            last = step[used * (n + 1) + last];
            priority.push_back(last);
            used |= bit(last);
        }
        for (int i : priority)
            cout << char('a' + i);
        cout << ' ';
        bind(priority);
        incumbent = loss(n, full, 0, nodes[n].value - f);
        search({});
        bind(priority);
        N d = loss(n, full, 0, incumbent, true);
        if (d != incumbent || d > nodes[n].value - f)
            throw runtime_error("queue bound mismatch");
        for (int i : priority)
            cout << char('a' + i);
        cout << ' ' << decimal(products[full]) << ' ' << decimal(f) << ' '
             << decimal(nodes[n].value - d) << ' ' << decimal(nodes[n].myopic) << ' '
             << decimal(nodes[n].value);
        for (int k = 0; k < 3; k++) {
            cout << ' ';
            tree(n, full, 0, k);
        }
        for (int i = 0; i < n; i++)
            cout << ' ' << decimal(expected(n, full, i));
        cout << "\n";
    }
};
int main() {
    Solver solver;
    solver.run();
}
