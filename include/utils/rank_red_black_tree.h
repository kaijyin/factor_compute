#pragma once

#include <cmath>
#include <cstddef>
#include <utility>

namespace factor_compute {
/**
 * @brief 实现一个用于计算排名的红黑树
 *
 * 能够在O(log n)时间复杂度内计算一个值的排名（小于等于该值的节点数量）
 * 支持多个相同值的节点（multiset语义）
 */
class RankRedBlackTree {
private:
  enum class Color { RED, BLACK };

  struct Node {
    double value;     // 节点存储的值
    Color color;      // 节点颜色
    Node *left;       // 左子节点
    Node *right;      // 右子节点
    Node *parent;     // 父节点
    size_t size;      // 以此节点为根的子树的节点数
    size_t dup_count; // 相同值的节点数量

    Node(double val)
        : value(val), color(Color::RED), left(nullptr), right(nullptr),
          parent(nullptr), size(1), dup_count(1) {}
  };

  Node *root_; // 树的根节点
  Node *nil_;  // NIL节点，表示叶子节点
  /**
   * @brief 获取节点的大小（如果为空则为0）
   */
  size_t size(Node *node) const { return node == nil_ ? 0 : node->size; }

  /**
   * @brief 更新节点的大小属性
   */
  void update_size(Node *node) {
    if (node == nil_)
      return;
    node->size = size(node->left) + size(node->right) + node->dup_count;
  }

  /**
   * @brief 左旋转
   */
  void left_rotate(Node *x) {
    Node *y = x->right;
    x->right = y->left;

    if (y->left != nil_)
      y->left->parent = x;

    y->parent = x->parent;

    if (x->parent == nullptr)
      root_ = y;
    else if (x == x->parent->left)
      x->parent->left = y;
    else
      x->parent->right = y;

    y->left = x;
    x->parent = y;

    // 更新节点大小
    update_size(x);
    update_size(y);
  }

  /**
   * @brief 右旋转
   */
  void right_rotate(Node *y) {
    Node *x = y->left;
    y->left = x->right;

    if (x->right != nil_)
      x->right->parent = y;

    x->parent = y->parent;

    if (y->parent == nullptr)
      root_ = x;
    else if (y == y->parent->left)
      y->parent->left = x;
    else
      y->parent->right = x;

    x->right = y;
    y->parent = x;

    // 更新节点大小
    update_size(y);
    update_size(x);
  }

  /**
   * @brief 插入修复
   *
   * 在插入节点后，恢复红黑树性质
   */
  void insert_fixup(Node *z) {
    while (z->parent != nullptr && z->parent->color == Color::RED) {
      if (z->parent == z->parent->parent->left) {
        Node *y = z->parent->parent->right;

        // Case 1: 叔节点为红色
        if (y != nil_ && y->color == Color::RED) {
          z->parent->color = Color::BLACK;
          y->color = Color::BLACK;
          z->parent->parent->color = Color::RED;
          z = z->parent->parent;
        } else {
          // Case 2: 叔节点为黑色，且z是右子节点
          if (z == z->parent->right) {
            z = z->parent;
            left_rotate(z);
          }

          // Case 3: 叔节点为黑色，且z是左子节点
          z->parent->color = Color::BLACK;
          z->parent->parent->color = Color::RED;
          right_rotate(z->parent->parent);
        }
      } else {
        Node *y = z->parent->parent->left;

        // Case 1: 叔节点为红色
        if (y != nil_ && y->color == Color::RED) {
          z->parent->color = Color::BLACK;
          y->color = Color::BLACK;
          z->parent->parent->color = Color::RED;
          z = z->parent->parent;
        } else {
          // Case 2: 叔节点为黑色，且z是左子节点
          if (z == z->parent->left) {
            z = z->parent;
            right_rotate(z);
          }

          // Case 3: 叔节点为黑色，且z是右子节点
          z->parent->color = Color::BLACK;
          z->parent->parent->color = Color::RED;
          left_rotate(z->parent->parent);
        }
      }
    }

    root_->color = Color::BLACK;
  }

  /**
   * @brief 删除修复
   *
   * 在删除节点后，恢复红黑树性质
   */
  void delete_fixup(Node *x) {
    while (x != root_ && (x == nil_ || x->color == Color::BLACK)) {
      if (x == x->parent->left) {
        Node *w = x->parent->right;

        // Case 1: 兄弟节点为红色
        if (w->color == Color::RED) {
          w->color = Color::BLACK;
          x->parent->color = Color::RED;
          left_rotate(x->parent);
          w = x->parent->right;
        }

        // Case 2: 兄弟节点是黑色，且兄弟节点的两个子节点都是黑色
        if ((w->left == nil_ || w->left->color == Color::BLACK) &&
            (w->right == nil_ || w->right->color == Color::BLACK)) {
          w->color = Color::RED;
          x = x->parent;
        } else {
          // Case 3: 兄弟节点是黑色，兄弟的左子节点是红色，右子节点是黑色
          if (w->right == nil_ || w->right->color == Color::BLACK) {
            if (w->left != nil_)
              w->left->color = Color::BLACK;
            w->color = Color::RED;
            right_rotate(w);
            w = x->parent->right;
          }

          // Case 4: 兄弟节点是黑色，兄弟的右子节点是红色
          w->color = x->parent->color;
          x->parent->color = Color::BLACK;
          if (w->right != nil_)
            w->right->color = Color::BLACK;
          left_rotate(x->parent);
          x = root_;
        }
      } else {
        Node *w = x->parent->left;

        // Case 1: 兄弟节点为红色
        if (w->color == Color::RED) {
          w->color = Color::BLACK;
          x->parent->color = Color::RED;
          right_rotate(x->parent);
          w = x->parent->left;
        }

        // Case 2: 兄弟节点是黑色，且兄弟节点的两个子节点都是黑色
        if ((w->left == nil_ || w->left->color == Color::BLACK) &&
            (w->right == nil_ || w->right->color == Color::BLACK)) {
          w->color = Color::RED;
          x = x->parent;
        } else {
          // Case 3: 兄弟节点是黑色，兄弟的右子节点是红色，左子节点是黑色
          if (w->left == nil_ || w->left->color == Color::BLACK) {
            if (w->right != nil_)
              w->right->color = Color::BLACK;
            w->color = Color::RED;
            left_rotate(w);
            w = x->parent->left;
          }

          // Case 4: 兄弟节点是黑色，兄弟的左子节点是红色
          w->color = x->parent->color;
          x->parent->color = Color::BLACK;
          if (w->left != nil_)
            w->left->color = Color::BLACK;
          right_rotate(x->parent);
          x = root_;
        }
      }
    }

    if (x != nil_)
      x->color = Color::BLACK;
  }

  /**
   * @brief 查找值为key的节点
   */
  Node *find_node(double key) const {
    Node *current = root_;
    while (current != nil_) {
      if (current->value == key) {
        return current;
      }
      if (key < current->value) {
        current = current->left;
      } else {
        current = current->right;
      }
    }
    return nil_;
  }

  /**
   * @brief 查找最小节点
   */
  Node *minimum(Node *node) const {
    while (node != nil_ && node->left != nil_) {
      node = node->left;
    }
    return node;
  }

  /**
   * @brief 在树中删除指定节点
   */
  std::pair<bool, size_t> remove_node(Node *z) {
    if (z == nil_)
      return {false, 0};

    if (z->dup_count > 1) {
      z->dup_count--;
      update_node_chain(z);
      return {true, z->dup_count};
    }

    Node *x, *y; // x是要删除的节点的子节点，y是要删除的节点
    if (z->left == nil_ || z->right == nil_)
      y = z;
    else
      y = minimum(z->right);
    if (y->left != nil_)
      x = y->left;
    else
      x = y->right;

    x->parent = y->parent;
    if (y->parent == nullptr)
      root_ = x;
    else if (y == y->parent->left)
      y->parent->left = x;
    else
      y->parent->right = x;

    if (y != z) {
      z->value = y->value;
      z->dup_count = y->dup_count;
    }

    // 用于记录从哪个节点开始更新size
    Node *update_start = y->parent;
    // 无论颜色如何，都需要更新节点大小
    if (update_start != nullptr)
      update_node_chain(update_start);

    if (y->color == Color::BLACK) {
      // 如果删除的是黑色节点，需要修复红黑树性质
      delete_fixup(x);
    }

    delete y;
    return {true, 0};
  }

  /**
   * @brief 用新节点替换旧节点
   */
  void transplant(Node *u, Node *v) {
    if (u->parent == nullptr)
      root_ = v;
    else if (u == u->parent->left)
      u->parent->left = v;
    else
      u->parent->right = v;

    if (v != nil_)
      v->parent = u->parent;
  }

  /**
   * @brief 删除整棵树
   */
  void delete_tree(Node *node) {
    if (node == nil_)
      return;

    delete_tree(node->left);
    delete_tree(node->right);
    delete node;
  }

  /**
   * @brief 更新从节点到根的路径上所有节点的大小
   */
  void update_node_chain(Node *node) {
    while (node != nil_ && node != nullptr) {
      update_size(node);
      node = node->parent;
    }
  }

public:
  /**
   * @brief 构造函数
   */
  RankRedBlackTree() {
    nil_ = new Node(0);
    nil_->color = Color::BLACK;
    nil_->size = 0;
    nil_->dup_count = 0;
    root_ = nil_;
  }

  /**
   * @brief 析构函数
   */
  ~RankRedBlackTree() {
    clear();
    delete nil_;
  }

  /**
   * @brief 清空树
   */
  void clear() {
    if (root_ != nil_) {
      delete_tree(root_);
      root_ = nil_;
    }
  }

  /**
   * @brief 插入值，并返回插入后该值的排名
   *
   * @param value 要插入的值
   */
  size_t insert(double value) {
    Node *y = nullptr;
    Node *x = root_;
    // 找到插入位置
    while (x != nil_) {
      y = x;
      x->size++; // 增加路径上每个节点的大小

      // 如果值相同，增加重复计数
      if (x->value == value) {
        x->dup_count++;
        return x->dup_count;
      }

      if (value < x->value)
        x = x->left;
      else
        x = x->right;
    }

    // 创建新节点
    Node *z = new Node(value);
    z->left = z->right = nil_;
    z->parent = y;

    // 插入新节点
    if (y == nullptr)
      root_ = z;
    else if (value < y->value)
      y->left = z;
    else
      y->right = z;

    // 修复红黑树性质
    insert_fixup(z);
    return z->dup_count;
  }

  /**
   * @brief 删除一个指定值的节点
   *
   * @param value 要删除的值
   */
  std::pair<bool, size_t> remove(double value) {
    Node *z = find_node(value);
    if (z == nil_) {
      return {false, 0};
    }
    return remove_node(z);
  }

  /**
   * @brief 计算小于value的节点数量和等于value的节点数量
   *
   * @param value 目标值
   * @return std::pair<size_t, size_t>
   * 第一个元素为小于value的节点数量，第二个元素为等于value的节点数量
   */
  std::pair<size_t, size_t> get_rank(double value) const {
    size_t less_than = 0;
    size_t equal_to = 0;
    Node *current = root_;

    while (current != nil_) {
      if (value < current->value) {
        // 如果当前值大于目标值，向左子树移动
        current = current->left;
      } else if (current->value == value) {
        // 如果找到等于目标值的节点
        // 加上左子树的节点数（小于当前值）
        less_than += size(current->left);
        // 返回当前节点的重复计数（等于当前值）
        equal_to = current->dup_count;
        break;
      } else {
        // 当前值小于目标值
        // 加上左子树的节点数和当前节点的重复计数（都小于目标值）
        less_than += size(current->left) + current->dup_count;
        // 向右子树移动
        current = current->right;
      }
    }

    return std::make_pair(less_than, equal_to);
  }

  double get_value(size_t rank) const {
    if (rank > size(root_)) {
      // 排名超出范围，返回NaN
      return std::numeric_limits<double>::quiet_NaN();
    }

    Node *current = root_;
    int current_rank = 0;

    while (current != nil_) {
      // 计算左子树的大小
      size_t left_size = size(current->left);

      // 判断目标值在当前节点、左子树还是右子树
      if (rank > current_rank + left_size &&
          rank <= current_rank + left_size + current->dup_count) {
        // 目标值就是当前节点的值
        return current->value;
      } else if (rank <= current_rank + left_size) {
        // 目标值在左子树
        current = current->left;
      } else {
        // 目标值在右子树，调整排名计算
        current_rank += left_size + current->dup_count;
        current = current->right;
      }
    }

    // 正常情况下不应该到达这里
    return std::numeric_limits<double>::quiet_NaN();
  }
  /**
   * @brief 获取树中节点总数
   *
   * @return size_t 节点总数
   */
  size_t size() const { return size(root_); }

  /**
   * @brief 判断树是否为空
   *
   * @return true 树为空
   * @return false 树不为空
   */
  bool empty() const { return root_ == nil_; }
};

} // namespace factor_compute