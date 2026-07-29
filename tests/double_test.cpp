#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

// 安全除法函数（处理特殊情况）
double safe_divide(double numerator, double denominator,
                   double fill_value = std::numeric_limits<double>::quiet_NaN())
{
  if (denominator == 0.0) {
    return fill_value;  // 如果除数为0，返回填充值
  }

  double result = numerator / denominator;

  // 检查结果是否为无穷大
  if (std::isinf(result)) {
    return fill_value;  // 如果结果溢出，返回填充值
  }

  // 检查结果是否为非常接近零的值（潜在下溢）
  if (result != 0.0 && std::fabs(result) < std::numeric_limits<double>::min()) {
    return 0.0;  // 返回精确的零
  }

  return result;
}

int main()
{
  std::cout << std::setprecision(20);  // 设置高精度输出
  std::cout << "===== Double 精度测试 =====" << std::endl;

  // 显示 double 的限制
  std::cout << "Double 最小正数值: " << std::numeric_limits<double>::min()
            << std::endl;
  std::cout << "Double 最大值: " << std::numeric_limits<double>::max()
            << std::endl;

  double normal_num = 1e-300;
  double very_large = 1e308;  // 接近 double 最大值
  double result1 = normal_num / very_large;

  //   result:0
  std::cout << "1.0 / 1e308 = " << result1 << std::endl;

  double normal_num2 = 1e30;
  double verysmall = 1e-308;
  double result2 = normal_num2 / verysmall;

  //   result:inf
  std::cout << "1.0 / 1e-308 = " << result2 << std::endl;

  double result3 = 1.0 / 0.0;

  //   result:inf
  std::cout << "1.0 / 0.0 = " << result3 << std::endl;
  //   result:inf
  std::cout << "inf*0.1 = " << (result3 * 0.1) << std::endl;
  //   result:nan
  std::cout << "inf*0 = " << (result3 * 0.0) << std::endl;
  return 0;
}
