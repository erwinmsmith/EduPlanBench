// Exact search over order AND choice of which teaching question to follow up.
// All scores use the common product of fitted marginal counts as denominator.
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>
using namespace std;
using N = __uint128_t;
using Key = uint64_t;
using Order = vector<int>;
constexpr int K = 11, HISTORY = K + 1;
int bit(int j) { return 1 << j; }
int low(int x) { return __builtin_ctz(x); }
string digits(N v) { return (v >= 10 ? digits(v / 10) : "") + char('0' + v % 10); }
struct State {
    int left, passed, open, paired = 0;
    Key key() const {
        return Key(left) | (Key(passed) << K) | (Key(open) << (2 * K)) |
               (Key(paired) << (3 * K));
    }
};
struct Action {
    int item, source; // zero for introduction, 1..n for live questions, HISTORY for archives
    bool operator==(Action b) const { return item == b.item && source == b.source; }
};
struct Value {
    N best = 0, local = 0;
    Action pick{-1, 0}, myopic{-1, 0};
};
struct Entry {
    N cost;
    Action pick;
};
struct Search {
    bool loose = false, scripted = false, synthesis = false;
    int pairs[1 << K] = {}, partners[K] = {};
    int n, full, w[K][2], reverse[K] = {}, future[K] = {}, prior[K] = {}, roots = 0;
    vector<int> rules[K];
    vector<N> product;
    unordered_map<Key, Value> dp;
    unordered_map<Key, Entry> memo;
    int restricted = 0;
    Order priority;
    N incumbent;
    Search() {
        int mode;
        cin >> n >> mode;
        loose = (mode == 1);
        scripted = (mode == 2 || mode == 4);
        synthesis = mode >= 3;
        if (!cin || n < 1 || n > K || mode < 0 || mode > 4)
            throw invalid_argument("agenda");
        full = bit(n) - 1;
        for (int i = 0; i < n; i++) {
            int m;
            cin >> w[i][0] >> w[i][1] >> reverse[i] >> m;
            if (!cin || w[i][0] < 0 || w[i][1] < 0 || w[i][0] > INT32_MAX - w[i][1] ||
                !(w[i][0] + w[i][1]) || m < 0)
                throw invalid_argument("counts");
            for (int r = 0; r < m; r++) {
                int x;
                cin >> x;
                if (!cin || x < 0 || x > full || (x & bit(i)))
                    throw invalid_argument("rule");
                if (!x)
                    roots |= bit(i);
                rules[i].push_back(x);
                for (int l = x; l; l &= l - 1)
                    future[low(l)] |= bit(i);
            }
        }
        if (synthesis) {
            int count = 0;
            for (int i = 0; i < n; i++)
                for (int m : rules[i])
                    if (__builtin_popcount(m) == 2 && !pairs[m]) {
                        if (count >= K)
                            throw invalid_argument("pair count");
                        pairs[m] = bit(count++);
                        for (int l = m; l; l &= l - 1)
                            partners[low(l)] |= m ^ bit(low(l));
                    }
            for (int i = 0; i < n; i++)
                future[i] |= partners[i];
        }
        product.assign(full + 1, 1);
        for (int l = 1; l <= full; l++) {
            int j = low(l), den = w[j][0] + w[j][1];
            N v = product[l ^ bit(j)];
            if (v > (N(-1) / (n + 1)) / den)
                throw overflow_error("frequency product");
            product[l] = v * den;
        }
    }
    State start() const { return {full, 0, 0}; }
    int sources(State s, int j) const {
        int result = 0;
        // A comparison produces a new paired record. An archived question
        // no longer dominates such a move. Test a comparison-first script too.
        int compare = partners[j] & s.open & s.passed;
        if (scripted && compare)
            return bit(1 + low(compare));
        // A direct use of the archive gives the same credit and leaves every
        // live question open, weakly dominating all other ways to ask j.
        if (roots & bit(j))
            return bit(HISTORY) | (compare << 1);
        result = compare;
        for (int x : rules[j])
            if ((x & s.passed) == x && (!pairs[x] || (s.paired & pairs[x]))) {
                result |= x & s.open;
                if (scripted && result)
                    return bit(1 + low(result));
            }
        for (int l = s.open & ~s.passed; l; l &= l - 1)
            if (reverse[low(l)] & bit(j))
                result |= bit(low(l));
        // For the post hoc script control the curriculum's first applicable
        // question is binding. Ordering and deferral are still reoptimized.
        if (scripted)
            return result ? bit(1 + low(result)) : 1;
        // Independent introductions are legal even if a link is possible.
        return (result << 1) | 1;
    }
    State advance(State s, Action a, int y) const {
        int j = a.item;
        if (a.source && a.source != HISTORY)
            s.open &= ~bit(a.source - 1);
        if (y && a.source && a.source != HISTORY && (s.passed & bit(a.source - 1)))
            s.paired |= pairs[bit(j) | bit(a.source - 1)];
        s.left ^= bit(j);
        s.passed |= y << j;
        // An unsolicited correct example may support an AND clause but
        // cannot verify a prediction that was never made. An error can
        // always be investigated, including on an introductory example.
        if (loose || a.source || !y)
            s.open |= bit(j);
        // Discard only open prompts with no possible unused destination.
        for (int l = s.open; l; l &= l - 1) {
            int i = low(l);
            if (!((s.passed & bit(i) ? future[i] : reverse[i]) & s.left &
                  (synthesis ? full : ~roots)))
                s.open ^= bit(i);
        }
        return s;
    }
    N gain(State s, Action a) const {
        return a.source ? w[a.item][1] * product[s.left ^ bit(a.item)] : 0;
    }
    Value compute(State s) {
        if (!s.left)
            return {};
        auto it = dp.find(s.key());
        if (it != dp.end())
            return it->second;
        Value v;
        N immediate = 0;
        for (int l = s.left; l; l &= l - 1) {
            int j = low(l);
            int options = sources(s, j);
            // On equal values prefer an explicit question to a new strand.
            while (options) {
                int src = low(options > 1 ? options & ~1 : 1);
                options ^= bit(src);
                Action a{j, src};
                N g = gain(s, a), f = g, m = g;
                for (int y = 0; y < 2; y++) {
                    auto next = compute(advance(s, a, y));
                    f += w[j][y] * next.best;
                    m += w[j][y] * next.local;
                }
                if (v.pick.item < 0 || f > v.best) {
                    v.best = f;
                    v.pick = a;
                }
                if (v.myopic.item < 0 || g > immediate || (g == immediate && m > v.local)) {
                    v.local = m;
                    immediate = g;
                    v.myopic = a;
                }
            }
        }
        dp.emplace(s.key(), v);
        return v;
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
    N loss(State s, int queue, N cap, bool render = false) {
        if (!s.left)
            return 0;
        if (!render && !queue && __builtin_popcount(s.left & restricted) <= 2)
            return 0;
        Key key = (s.key() << K) | queue;
        auto hit = memo.find(key);
        if (hit != memo.end())
            return hit->second.cost;
        auto v = compute(s);
        N best = cap + 1;
        Action action{-1, 0};
        for (int l = s.left; l && best;) {
            int j = l == s.left ? v.pick.item : low(l);
            l ^= bit(j);
            int next = project(s.left, queue, j);
            if (next < 0)
                continue;
            int options = sources(s, j);
            while (options && best) {
                int src = j == v.pick.item && (options & bit(v.pick.source))
                              ? v.pick.source
                              : low(options > 1 ? options & ~1 : 1);
                options ^= bit(src);
                Action a{j, src};
                N val = gain(s, a);
                State child[2];
                for (int y = 0; y < 2; y++) {
                    child[y] = advance(s, a, y);
                    val += w[j][y] * compute(child[y]).best;
                }
                N d = v.best - val;
                int y = w[j][1] > w[j][0];
                for (int k = 0; k < 2 && d < best; k++, y ^= 1) {
                    int c = w[j][y];
                    if (!c)
                        continue;
                    N bound = (best - 1 - d) / c;
                    N extra = loss(child[y], next, bound, render);
                    if (extra > bound) {
                        d = best;
                        break;
                    }
                    d += extra * c;
                }
                if (d < best) {
                    best = d;
                    action = a;
                }
            }
        }
        if (action.item >= 0)
            memo.emplace(key, Entry{best, action});
        return best;
    }
    void constrain(const Order &order) {
        memo.clear();
        restricted = 0;
        for (int j : order) {
            prior[j] = restricted;
            restricted |= bit(j);
        }
    }
    void enumerate(const Order &order) {
        if (!incumbent)
            return;
        int j = order.size();
        if (j > 2) {
            constrain(order);
            N d = loss(start(), 0, incumbent - 1);
            if (d >= incumbent)
                return;
            if (j == n) {
                incumbent = d;
                priority = order;
                return;
            }
        }
        for (int i = j; i >= 0; i--) {
            auto o = order;
            o.insert(o.begin() + i, j);
            enumerate(o);
        }
    }
    void tree(State s, int queue, int mode) {
        if (!s.left)
            return;
        Action a = mode == 1 ? compute(s).myopic : compute(s).pick;
        int next = 0;
        if (mode == 2) {
            auto it = memo.find((s.key() << K) | queue);
            if (it != memo.end())
                a = it->second.pick;
            else {
                // No fitted mass. Follow the remaining original order and
                // attach the first available legitimate question, if any.
                int left = s.left == queue ? queue : s.left & ~queue;
                for (int j : priority)
                    if (left & bit(j)) {
                        int b = sources(s, j);
                        a = {j, low(b > 1 ? b & ~1 : 1)};
                        break;
                    }
            }
            next = project(s.left, queue, a.item);
            if (next < 0)
                throw logic_error("invalid priority");
        }
        cout << char('a' + a.item) << char('a' + a.source);
        for (int y = 0; y < 2; y++)
            tree(advance(s, a, y), next, mode);
    }
    void run() {
        Value v = compute(start());
        State s = start();
        while (s.left) {
            Action a = compute(s).pick;
            priority.push_back(a.item);
            s = advance(s, a, w[a.item][1] >= w[a.item][0]);
        }
        constrain(priority);
        incumbent = loss(start(), 0, v.best);
        enumerate({});
        constrain(priority);
        if (loss(start(), 0, incumbent, true) != incumbent)
            throw logic_error("loss mismatch");
        cout << digits(product[full]) << ' ' << digits(v.best) << ' ' << digits(v.local)
             << ' ' << digits(v.best - incumbent) << ' ';
        for (int j : priority)
            cout << char('a' + j);
        for (int k = 0; k < 3; k++) {
            cout << ' ';
            tree(start(), 0, k);
        }
        cout << '\n';
    }
};
int main() {
    Search solver;
    solver.run();
}
