// Exact branch and bound over permutations of the course tests. After a fixed
// prefix, allow each branch to reorder the remaining tests independently.
// This relaxes the fixed-order restriction, giving a lower bound for pruning.
#include <algorithm>
#include <iostream>
#include <numeric>
#include <vector>
using namespace std;

struct Node {
    int weight;
    vector<vector<int>> next;
};
struct Search {
    int n, root, best, infinity, epoch = 0;
    vector<Node> nodes;
    vector<int> prefix, answer;
    vector<vector<int>> free_cost, seen, cache;

    int any(int s, int remaining) {
        if (!nodes[s].weight) return 0;
        int &val=free_cost[s][remaining];
        if (val>=0) return val;
        val=infinity;
        for (int bits=remaining; bits; bits &= bits-1) {
            int j=__builtin_ctz(bits);
            const auto &kids=nodes[s].next[j];
            if (kids.empty()) continue;
            int cost=nodes[s].weight;
            for(int child:kids){
                cost+=any(child, remaining ^ (1<<j));
                if(cost>=val) break;
            }
            val=min(val,cost);
        }
        return val;
    }

    int bound(int s, int at, int rest) {
        if (!nodes[s].weight) return 0;
        if (at==int(prefix.size())) return any(s,rest);
        if (seen[s][at]==epoch) return cache[s][at];
        int v=bound(s,at+1,rest);  // skip, even when the test is informative
        const auto &kids=nodes[s].next[prefix[at]];
        if (!kids.empty()) {
            int cost=nodes[s].weight;
            for(int child:kids) {
                cost+=bound(child,at+1,rest);
                if(cost>=v) break;
            }
            v=min(v,cost);
        }
        seen[s][at]=epoch;
        return cache[s][at]=v;
    }

    void visit(int remaining) {
        if(!remaining) {
            ++epoch;
            int v=bound(root,0,0);
            if(v<best) {best=v;answer=prefix;}
            return;
        }
        vector<pair<int,int>> trials;
        for (int bits=remaining; bits; bits &= bits-1) {
            int j=__builtin_ctz(bits);
            prefix.push_back(j);
            ++epoch;
            int v=bound(root,0,remaining ^ (1<<j));
            prefix.pop_back();
            if(v<best) trials.emplace_back(v,j);
        }
        sort(trials.begin(),trials.end());
        for(auto [v,j]:trials) {
            if(v>=best) break;
            prefix.push_back(j);
            visit(remaining ^ (1<<j));
            prefix.pop_back();
        }
    }

    void run() {
        int count;
        cin>>n>>count>>root;
        nodes.resize(count);
        for(auto &x:nodes) {
            cin>>x.weight;
            x.next.resize(n);
            for(auto &kids:x.next) {
                int length;
                cin>>length;
                kids.resize(length);
                for(int &i:kids) cin>>i;
            }
        }
        // The full instructor sequence always solves a well-formed problem.
        best=infinity=1+n*nodes[root].weight;
        free_cost.assign(count,vector<int>(1<<n,-1));
        seen.assign(count,vector<int>(n,0));
        cache=seen;
        visit((1<<n)-1);
        cout<<best;
        for(int j:answer) cout<<' '<<j;
        cout<<'\n';
    }
};

int main() { Search solver; solver.run(); }
