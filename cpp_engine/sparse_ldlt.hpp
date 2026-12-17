#pragma once

#include <algorithm>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

namespace imcf {

struct RCMOrdering {
    std::vector<int> perm;      // new_idx -> old_idx
    std::vector<int> inv_perm;  // old_idx -> new_idx
    std::vector<int> first_col; // first non-zero col in lower triangle for each new_row
};

inline RCMOrdering build_rcm_skyline_profile(
    int n_free,
    const std::vector<int>& tri_free_indices // flattened 3 ints per tri (< 0 means Dirichlet node)
) {
    RCMOrdering out;
    out.perm.reserve(n_free);
    out.inv_perm.assign(n_free, -1);
    if (n_free == 0) return out;

    std::vector<std::vector<int>> adj(n_free);
    const size_t n_tris = tri_free_indices.size() / 3;
    for (size_t t = 0; t < n_tris; ++t) {
        int v[3] = {tri_free_indices[3 * t], tri_free_indices[3 * t + 1], tri_free_indices[3 * t + 2]};
        for (int a = 0; a < 3; ++a) {
            if (v[a] < 0) continue;
            for (int b = a + 1; b < 3; ++b) {
                if (v[b] < 0) continue;
                adj[v[a]].push_back(v[b]);
                adj[v[b]].push_back(v[a]);
            }
        }
    }
    for (int i = 0; i < n_free; ++i) {
        auto& nb = adj[i];
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    // Standard Cuthill-McKee over each connected component, then reverse
    std::vector<bool> visited(n_free, false);
    std::vector<int> order;
    order.reserve(n_free);
    for (int start = 0; start < n_free; ++start) {
        if (visited[start]) continue;
        // Find a min-degree seed inside this unvisited component via lightweight scan/first
        int seed = start;
        std::queue<int> q;
        visited[seed] = true;
        q.push(seed);
        std::vector<int> comp;
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            comp.push_back(u);
            std::vector<int> nbs;
            for (int w : adj[u]) {
                if (!visited[w]) {
                    visited[w] = true;
                    nbs.push_back(w);
                }
            }
            std::sort(nbs.begin(), nbs.end(), [&](int x, int y) {
                if (adj[x].size() != adj[y].size()) return adj[x].size() < adj[y].size();
                return x < y;
            });
            for (int w : nbs) q.push(w);
        }
        std::reverse(comp.begin(), comp.end());
        order.insert(order.end(), comp.begin(), comp.end());
    }

    out.perm = std::move(order);
    for (int new_i = 0; new_i < n_free; ++new_i) {
        out.inv_perm[out.perm[new_i]] = new_i;
    }

    out.first_col.resize(n_free);
    for (int new_i = 0; new_i < n_free; ++new_i) {
        int old_i = out.perm[new_i];
        int f = new_i;
        for (int old_nb : adj[old_i]) {
            int new_nb = out.inv_perm[old_nb];
            if (new_nb < f) f = new_nb;
        }
        out.first_col[new_i] = f;
    }
    return out;
}

template <typename Scalar>
class SkylineLDLT {
public:
    explicit SkylineLDLT(const std::vector<int>& first_col)
        : n_(static_cast<int>(first_col.size())), first_(first_col) {
        row_offset_.resize(n_ + 1, 0);
        for (int i = 0; i < n_; ++i) {
            row_offset_[i + 1] = row_offset_[i] + static_cast<size_t>(i - first_[i]);
        }
        lower_.assign(row_offset_[n_], Scalar(0.0));
        diag_.assign(n_, Scalar(0.0));
        w_.assign(n_, Scalar(0.0));
    }

    int size() const { return n_; }
    size_t nnz_profile() const { return lower_.size() + static_cast<size_t>(n_); }

    void zero() {
        std::fill(lower_.begin(), lower_.end(), Scalar(0.0));
        std::fill(diag_.begin(), diag_.end(), Scalar(0.0));
    }

    // Add to symmetric matrix entry (r, c) in reordered coordinates (stores lower triangle + diag)
    void add_entry(int r, int c, const Scalar& val) {
        if (r == c) {
            diag_[r] += val;
            return;
        }
        if (r < c) std::swap(r, c);
        // Now r > c, must have c >= first_[r]
        lower_[row_offset_[r] + static_cast<size_t>(c - first_[r])] += val;
    }

    bool factorize(double min_pivot = 1e-280) {
        for (int j = 0; j < n_; ++j) {
            const int fj = first_[j];
            Scalar* const L_j = lower_.data() + row_offset_[j];
            for (int k = fj; k < j; ++k) {
                const int fk = first_[k];
                const int m0 = (fj > fk) ? fj : fk;
                Scalar s = L_j[k - fj];
                const Scalar* const L_k = lower_.data() + row_offset_[k];
                for (int m = m0; m < k; ++m) {
                    s -= w_[m] * L_k[m - fk];
                }
                w_[k] = s;
                L_j[k - fj] = s / diag_[k];
            }
            Scalar dj = diag_[j];
            for (int m = fj; m < j; ++m) {
                dj -= w_[m] * L_j[m - fj];
            }
            if (!(dj > Scalar(min_pivot))) {
                return false;
            }
            diag_[j] = dj;
        }
        return true;
    }

    void solve(const std::vector<Scalar>& rhs, std::vector<Scalar>& x) const {
        x = rhs;
        // Forward substitution: L * y = b
        for (int j = 0; j < n_; ++j) {
            const int fj = first_[j];
            const Scalar* const L_j = lower_.data() + row_offset_[j];
            Scalar sum = x[j];
            for (int m = fj; m < j; ++m) {
                sum -= L_j[m - fj] * x[m];
            }
            x[j] = sum;
        }
        // Diagonal scale: D * z = y
        for (int j = 0; j < n_; ++j) {
            x[j] = x[j] / diag_[j];
        }
        // Back substitution: L^T * x = z
        for (int j = n_ - 1; j >= 0; --j) {
            const int fj = first_[j];
            const Scalar* const L_j = lower_.data() + row_offset_[j];
            const Scalar xj = x[j];
            for (int m = fj; m < j; ++m) {
                x[m] -= L_j[m - fj] * xj;
            }
        }
    }

private:
    int n_ = 0;
    std::vector<int> first_;
    std::vector<size_t> row_offset_;
    std::vector<Scalar> lower_;
    std::vector<Scalar> diag_;
    std::vector<Scalar> w_;
};

}  // namespace imcf
