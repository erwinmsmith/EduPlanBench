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
    array<int, K> upstream{}, downstream{};
    array<Move, K> moves;
};
struct Solver {
    int n, full, parents[K], batch[K], before[K], restricted = 0, flag[K], w[K][2];
    bool joint, stack = false;
    vector<N> mass, yes, no;
    vector<int> seen, needed;
    bool bridge = false;
    vector<State> states;
    unordered_map<int, int> ids;
    Order fixed, priority, layout;
    N incumbent;
    unordered_map<uint64_t, Entry> memo;
    Solver(bool use_bridge) : bridge(use_bridge) {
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
            if (bridge && (parents[j] & ~batch[j]))
                throw invalid_argument("missing diagnostic evidence");
            layout.push_back(j);
        }
        mass.assign(full + 1, 1);
        yes = no = mass;
        seen.assign(full + 1, 0);
        needed.assign(full + 1, 0);
        for (int l = 1; l <= full; l++) {
            int j = low(l), r = l ^ bit(j), den = w[j][0] + w[j][1];
            if (mass[r] > (N(-1) / (n + 1)) / den)
                throw overflow_error("counts");
            mass[l] = mass[r] * den;
            no[l] = no[r] * w[j][0];
            yes[l] = yes[r] * w[j][1];
            seen[l] = seen[r] | batch[j];
            needed[l] = needed[r] | bit(j) | (bridge ? parents[j] : 0);
        }
        // Priority projections insert high-degree items first, independently of the marks.
        stable_sort(layout.begin(), layout.end(), [&](int i, int j) {
            return __builtin_popcount(batch[i]) > __builtin_popcount(batch[j]);
        });
        states.reserve(1 << n);
    }
    int required(int j, int errors) const {
        if (errors & bit(j))
            return 0;
        int wrong = errors & parents[j];
        if (bridge && (wrong || flag[j]))
            return wrong;
        return flag[j] ? 0 : parents[j];
    }
    bool valid(int u, int j, bool failed) const {
        int supplied = u & parents[j];
        return failed || flag[j] ? supplied == 0 : supplied == parents[j];
    }
    template <class F> void outcomes(int u, int errors, int j, F f) const {
        int v = u | bit(j), fresh = seen[v] ^ seen[u];
        for (int good = fresh;; good = (good - 1) & fresh) {
            int missed = fresh ^ good, all = errors | missed;
            f(v, all & needed[full ^ v], no[missed] * yes[good],
              (u & parents[j]) == required(j, all));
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
        if (joint && s.value && seen[u] == full) {
            int left = full ^ u;
            for (int l = left; l; l &= l - 1) {
                int j = low(l), prior = required(j, e) & left;
                s.upstream[j] |= prior;
                for (int a = parents[j] & left & ~prior; a; a &= a - 1)
                    s.upstream[low(a)] |= bit(j);
            }
            for (int a = left; a; a &= a - 1) {
                int j = low(a);
                for (int l = left; l; l &= l - 1)
                    if (s.upstream[low(l)] & bit(j))
                        s.upstream[low(l)] |= s.upstream[j];
            }
            for (int l = left; l; l &= l - 1) {
                int j = low(l);
                for (int a = s.upstream[j]; a; a &= a - 1)
                    s.downstream[low(a)] |= bit(j);
            }
        }
        int id = states.size();
        ids.emplace(k, id);
        states.push_back(std::move(s));
        return id;
    }
    // Joint success is a conjunction over targets, now correlated through
    // the grades of shared ancestors. Keep the still-compatible papers.
    N bestJoint = 0;
    vector<N> probabilities;
    vector<vector<int>> needs;
    void fixedJoint(int used, const vector<int> &rows, Order &path) {
        if (used == full) {
            N value = 0;
            for (int r : rows)
                value += probabilities[r];
            if (value > bestJoint) {
                fixed = path;
                bestJoint = value;
            }
            return;
        }
        for (int l = full ^ used; l; l &= l - 1) {
            int j = low(l), shown = used & parents[j];
            vector<int> keep;
            N bound = 0;
            // If a remaining target needs some other set of already worked
            // sources, no continuation can repair that prefix.
            int v = used | bit(j);
            for (int r : rows) {
                if (shown != needs[r][j])
                    continue;
                bool feasible = true;
                for (int z = full ^ v; z; z &= z - 1) {
                    int k = low(z);
                    if (v & parents[k] & ~needs[r][k]) {
                        feasible = false;
                        break;
                    }
                }
                if (feasible) {
                    keep.push_back(r);
                    bound += probabilities[r];
                }
            }
            if (bound <= bestJoint)
                continue;
            path.push_back(j);
            fixedJoint(v, keep, path);
            path.pop_back();
        }
    }
    N bridgeFixed() {
        vector<vector<N>> marginal(n, vector<N>(full + 1));
        vector<int> rows;
        for (int r = 0; r <= full; r++) {
            N prob = no[r] * yes[full ^ r];
            probabilities.push_back(prob);
            needs.emplace_back();
            for (int j = 0; j < n; j++) {
                int m = required(j, r);
                needs.back().push_back(m);
                marginal[j][m] += prob;
            }
            if (prob)
                rows.push_back(r);
        }
        if (joint) {
            Order path;
            fixedJoint(0, rows, path);
            return bestJoint;
        }
        vector<N> best(full + 1);
        vector<int> pick(full + 1, -1);
        for (int u = full - 1; u >= 0; u--) {
            for (int l = full ^ u; l; l &= l - 1) {
                int j = low(l);
                N x = marginal[j][u & parents[j]] + best[u | bit(j)];
                if (pick[u] < 0 || x > best[u]) {
                    pick[u] = j;
                    best[u] = x;
                }
            }
        }
        for (int u = 0; u != full; u |= bit(pick[u]))
            fixed.push_back(pick[u]);
        return best[0];
    }
    // Select the best opening, then the best fixed tail for each first
    // observation. No future marks may change that tail.
    void once() {
        if (!joint || !bridge)
            throw invalid_argument("requires reconstruction GSR");
        bridgeFixed();
        N best = 0;
        int first = -1;
        vector<Order> result;
        for (int j = 0; j < n; j++) {
            vector<vector<int>> by(full + 1);
            for (int r = 0; r <= full; r++)
                if (probabilities[r] && !needs[r][j])
                    by[r & batch[j]].push_back(r);
            N total = 0;
            vector<Order> plans;
            for (int errors = 0; errors <= full; errors++)
                if (!(errors & ~batch[j])) {
                    Order path{j};
                    fixed.clear();
                    bestJoint = 0;
                    fixedJoint(bit(j), by[errors], path);
                    if (fixed.empty()) {
                        fixed = path;
                        for (int k = 0; k < n; k++)
                            if (k != j)
                                fixed.push_back(k);
                    }
                    plans.push_back(fixed);
                    total += bestJoint;
                }
            if (first < 0 || total > best) {
                first = j;
                best = total;
                result = std::move(plans);
            }
        }
        cout << digits(mass[full]) << ' ' << digits(best) << ' ' << first;
        for (const auto &order : result) {
            cout << ' ';
            for (int j : order)
                cout << char('a' + j);
        }
        cout << '\n';
    }
    N bestFixed() {
        if (bridge)
            return bridgeFixed();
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
            if (stack ? (left & restricted & ~(before[j] | bit(j))) : (queue & before[j]))
                return -1;
            return (left & restricted) ^ bit(j);
        }
        return queue | (left & before[j]);
    }
    // With all remaining outcomes visible, perfect completion is a precedence
    // problem. Project the transitive order onto the restricted priority.
    bool feasible(const State &s, int queue) const {
        int remaining = restricted & ~s.used, first = 0, second = queue;
        for (int l = remaining; l; l &= l - 1) {
            int j = low(l), later = remaining & ~before[j];
            if (s.upstream[j] & later) {
                second |= bit(j);
                if (!stack)
                    first |= s.upstream[j] & later;
            }
            if (stack && (s.downstream[j] & later))
                first |= bit(j);
        }
        if (!stack)
            for (int l = first; l; l &= l - 1)
                first |= remaining & s.upstream[low(l)];
        return !(first & second);
    }
    N loss(int id, int queue, N cap, bool render = false) {
        const auto &s = states[id];
        int left = full ^ s.used;
        if (!left)
            return 0;
        if (!render && !queue && __builtin_popcount(left & restricted) <= 2)
            return 0;
        if (!render && !s.value)
            return 0;
        if (!render && joint && seen[s.used] == full)
            return !feasible(s, queue);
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
                        if (!stack || left != queue)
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
        if (stack && incumbent) {
            // A reverse topological scan can elicit failures and stack successes.
            Order candidate{s.pick};
            int pending = full ^ bit(s.pick);
            while (pending) {
                int selected = -1;
                for (int i = 0; i < n; i++)
                    if (pending & bit(i)) {
                        bool child = false;
                        for (int j = 0; j < n; j++)
                            if ((pending & bit(j)) && (parents[j] & bit(i)))
                                child = true;
                        if (!child) {
                            selected = i;
                            break;
                        }
                    }
                if (selected < 0)
                    throw invalid_argument("cycle");
                candidate.push_back(selected);
                pending ^= bit(selected);
            }
            constrain(candidate);
            N d = loss(root, 0, incumbent - 1);
            if (d < incumbent) {
                incumbent = d;
                priority = candidate;
            }
        }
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
    bool bridge = argc == 2 && string(argv[1]).find("--bridge") == 0;
    bool partial = argc == 2 && (string(argv[1]) == "--adaptive" ||
                                 string(argv[1]) == "--bridge-adaptive");
    bool lifo =
        argc == 2 && (string(argv[1]) == "--stack" || string(argv[1]) == "--bridge-stack");
    if (argc == 2 && string(argv[1]) == "--bridge-once") {
        Solver s(true);
        s.once();
        return 0;
    }
    if (argc != 1 && !partial && !lifo && string(argv[1]) != "--bridge")
        return 2;
    Solver s(bridge);
    s.stack = lifo;
    s.run(partial);
}
