#include <stdio.h>

enum OperationType {
	OP_NONE,
	OP_ADD,
	OP_SUBTRACT,
	OP_MUL2,
	OP_RELU
};

struct Node {
	size_t num_inputs;
	struct Node **inputs;
	double value;
	double grad;
	enum OperationType op_type;
};

void compute_gradients(struct Node *output) {
	output->grad = 1.0;
	struct Node *stack[1024];
	stack[0] = output;
	size_t count = 1;
	while(count--) {
		struct Node *curr_node = stack[count];
		switch(curr_node->op_type) {
			case OP_NONE : break;
			case OP_ADD : {
				for(size_t i = 0; i < curr_node->num_inputs; i++) {
					curr_node->inputs[i]->grad += curr_node->grad;
					stack[count++] = curr_node->inputs[i];
				}
				break;
			}
			case OP_SUBTRACT : {
				curr_node->inputs[0]->grad += curr_node->grad;
				curr_node->inputs[1]->grad -= curr_node->grad;
				
				stack[count++] = curr_node->inputs[0];
				stack[count++] = curr_node->inputs[1];
				break;
			}
			case OP_MUL2 : {
				curr_node->inputs[0]->grad += curr_node->inputs[1]->value * curr_node->grad;
				curr_node->inputs[1]->grad += curr_node->inputs[0]->value * curr_node->grad;
				stack[count++] = curr_node->inputs[0];
				stack[count++] = curr_node->inputs[1];
				break;
			}
			case OP_RELU : {
				curr_node->inputs[0]->grad += (curr_node->inputs[0]->value > 0.0) ? curr_node->grad : 0.0;
				stack[count++] = curr_node->inputs[0];
				break;
			}
		}
	}
}

double calculate(struct Node *node) {
	switch(node->op_type) {
		case OP_NONE : break;
		case OP_ADD : {
			node->value = 0.0;
			for(size_t i = 0; i < node->num_inputs; i++) {
				node->value += calculate(node->inputs[i]);
			}
			break;
		}
		case OP_SUBTRACT : {
			node->value = calculate(node->inputs[0]) - calculate(node->inputs[1]);
			break;
		}
		case OP_MUL2 : {
			node->value = calculate(node->inputs[0]) * calculate(node->inputs[1]);
			break;
		}
		case OP_RELU : {
			double value = calculate(node->inputs[0]);
			node->value = (value > 0.0) ? value : 0.0;
			break;	
		}
	}
	return node->value;
}

int main(void) {
	struct Node input;
	input.num_inputs = 0;
	input.inputs = NULL;
	input.grad = 0.0;
	input.op_type = OP_NONE;

	struct Node weight;
	weight.value = 1.0;
	weight.num_inputs = 0;
	weight.inputs = NULL;
	weight.grad = 0.0;
	weight.op_type = OP_NONE;

	struct Node bias;
	bias.value = 0.0;
	bias.num_inputs = 0;
	bias.inputs = NULL;
	bias.grad = 0.0;
	bias.op_type = OP_NONE;

	struct Node mul;
	mul.value = 0.0;
	mul.num_inputs = 2;
	struct Node *mul_inputs[2] = {&input, &weight};
	mul.inputs = mul_inputs;
	mul.grad = 0.0;
	mul.op_type = OP_MUL2;

	struct Node result;
	result.value = 0.0;
	result.num_inputs = 2;
	struct Node *result_inputs[2] = {&mul, &bias};
	result.inputs = result_inputs;
	result.grad = 0.0;
	result.op_type = OP_ADD;

	struct Node actual;
	actual.num_inputs = 0;
	actual.inputs = NULL;
	actual.grad = 0.0;
	actual.op_type = OP_NONE;

	struct Node difference;
	difference.value = 0.0;
	difference.num_inputs = 2;
	struct Node *difference_inputs[2] = {&result, &actual};
	difference.inputs = difference_inputs;
	difference.grad = 0.0;
	difference.op_type = OP_SUBTRACT;
	
	struct Node loss;
	loss.num_inputs = 2;
	struct Node *loss_inputs[2] = {&difference, &difference};
	loss.inputs = loss_inputs;
	loss.grad = 0.0;
	loss.op_type = OP_MUL2;

	for(int i = 0; i < 100000; i++) {
		double x = i % 50 * 3.52 / 50.0;
		input.value = x;
		actual.value = x * 0.785 + 1.895;
		calculate(&loss);
		compute_gradients(&loss);
		weight.value -= weight.grad * 0.0001;
		bias.value -= bias.grad * 0.0001;
		if(i % 1000 == 0) printf("weight: %lf, bias: %lf\n", weight.value, bias.value);	
		input.grad = 0.0;
		weight.grad = 0.0;
		bias.grad = 0.0;
		mul.grad = 0.0;
		result.grad = 0.0;
		actual.grad = 0.0;
		difference.grad = 0.0;
		loss.grad = 0.0;
	}	
	return 0;
}
