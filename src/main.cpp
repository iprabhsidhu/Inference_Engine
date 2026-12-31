#include "tensor.h"
#include <iostream>

int main()
{
	try {
		Tensor A = Tensor::from_vector<float>({ 2, 3 }, { 1, 2, 3, 4, 5, 6}, { DeviceType::CUDA, 0 });
		Tensor B = Tensor::from_vector<int8_t>({2,2,3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {DeviceType::CUDA, 0});
		Tensor C = (A + B) * 10;
		C.print();
		std::cout << C.shape();
	}
	catch (std::exception& e)
	{
		std::cerr << "Exception: " << e.what() << std::endl;
		return 1;
	}
}