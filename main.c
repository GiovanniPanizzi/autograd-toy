#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>

struct Matrix {
	double *cells;
	size_t rows;
	size_t cols;
};

double *get_cell(struct Matrix *m, size_t row, size_t col) {
	if(row > m->rows || col > m->cols) return NULL;
	return &(m->cells[m->cols * row + col]);
}

void mul(struct Matrix* first, struct Matrix* second, struct Matrix* result) {
	for(size_t i = 0; i < result->rows; i++) {
		for(size_t j = 0; j < result->cols; j++) {
			double *cell = get_cell(result, i, j);
			*cell = 0.0;
			for(size_t k = 0; k < first->cols; k++) {
				*cell += *(get_cell(first, i, k)) * *(get_cell(second, k, j));
			}
		}
	}
}

/* This enum is used to know what type
 * of operation a computation Node represents */
enum OperationType {
	OP_NONE,
	OP_ADD,
	OP_SUBTRACT,
	OP_MUL2,
	OP_RELU
};

/* This struct represents a node of a
 * computational graph. It contains the
 * local topology of the node and some useful
 * values.*/
struct Node {
	size_t num_inputs;
	struct Node **inputs;
	size_t num_forward_nodes;
	struct Node **forward_nodes;
	double value;
	double grad;
	enum OperationType op_type;
	bool visited;
};

/* These functions are used to initialize 
 * computation nodes and update the topology.*/
void init_par(struct Node *node, double value) {
	node->grad = 0.0;
	node->visited = 0;
	node->num_forward_nodes = 0;
	node->forward_nodes = NULL;

	node->num_inputs = 0;
	node->inputs = NULL;
	node->value = value;
	node->op_type = OP_NONE;
}

void init_add(struct Node *node, size_t count, ...) {
	node->grad = 0.0;
	node->visited = 0;
	node->num_forward_nodes = 0;
	node->forward_nodes = NULL;

	node->num_inputs = count;
	node->inputs = malloc(count * sizeof(struct Node*));
	va_list args;
	va_start(args, count);
	for(size_t i = 0; i < count; i++) {
		node->inputs[i] = va_arg(args, struct Node*);
		struct Node *par = node->inputs[i];
		par->num_forward_nodes++;
		par->forward_nodes = realloc(par->forward_nodes, par->num_forward_nodes * sizeof(struct Node*));
		par->forward_nodes[par->num_forward_nodes - 1] = node;
	}
	va_end(args);
	node->value = 0.0;
	node->op_type = OP_ADD;
}

void init_diff(struct Node *node, struct Node *first_par, struct Node *second_par) {
	if(first_par == second_par) {
		printf("You can't subtract x from x.\n");
		return;
	}
	node->grad = 0.0;
	node->visited = 0;
	node->num_forward_nodes = 0;
	node->forward_nodes = NULL;

	node->num_inputs = 2;
	node->inputs = malloc(2 * sizeof(struct Node*));
	node->inputs[0] = first_par;
	node->inputs[1] = second_par;

	first_par->num_forward_nodes++;
	first_par->forward_nodes = realloc(first_par->forward_nodes, first_par->num_forward_nodes * sizeof(struct Node*));
	first_par->forward_nodes[first_par->num_forward_nodes - 1] = node;
	
	second_par->num_forward_nodes++;
	second_par->forward_nodes = realloc(second_par->forward_nodes, second_par->num_forward_nodes * sizeof(struct Node*));
	second_par->forward_nodes[second_par->num_forward_nodes - 1] = node;

	node->value = 0.0;
	node->op_type = OP_SUBTRACT;
}

void init_mul2(struct Node *node, struct Node *first_par, struct Node *second_par) {
	node->grad = 0.0;
	node->visited = 0;
	node->num_forward_nodes = 0;
	node->forward_nodes = NULL;

	node->num_inputs = 2;
	node->inputs = malloc(2 * sizeof(struct Node*));
	node->inputs[0] = first_par;
	node->inputs[1] = second_par;

	first_par->num_forward_nodes++;
	first_par->forward_nodes = realloc(first_par->forward_nodes, first_par->num_forward_nodes * sizeof(struct Node*));
	first_par->forward_nodes[first_par->num_forward_nodes - 1] = node;
	
	second_par->num_forward_nodes++;
	second_par->forward_nodes = realloc(second_par->forward_nodes, second_par->num_forward_nodes * sizeof(struct Node*));
	second_par->forward_nodes[second_par->num_forward_nodes - 1] = node;

	node->value = 0.0;
	node->op_type = OP_MUL2;
}

void init_relu(struct Node *node, struct Node *par) {
	node->grad = 0.0;
	node->visited = 0;
	node->num_forward_nodes = 0;
	node->forward_nodes = NULL;

	node->num_inputs = 1;
	node->inputs = malloc(1 * sizeof(struct Node*));
	node->inputs[0] = par;

	par->num_forward_nodes++;
	par->forward_nodes = realloc(par->forward_nodes, par->num_forward_nodes * sizeof(struct Node*));
	par->forward_nodes[par->num_forward_nodes - 1] = node;
	
	node->value = 0.0;
	node->op_type = OP_RELU;
}

/* function used to free node memory */
void free_node(struct Node *node) {
	if(node == NULL) return;
	node->num_inputs = 0;
	if(node->inputs != NULL) free(node->inputs);
	node->num_forward_nodes = 0;
	if(node->forward_nodes != NULL) free(node->forward_nodes);
}

/* This function takes a node and it calculates its
 * gradient based on the outputs it finds, via a
 * DFS exploration. It uses node->visited and modifies it.*/
void compute_gradient(struct Node *node) {
	if(node->visited) return;
	node->visited = 1;
	if(!node->num_forward_nodes) {
		node->grad = 1.0;
		return;
	}
	for(size_t i = 0; i < node->num_forward_nodes; i++) {
		struct Node *curr_node = node->forward_nodes[i];
		compute_gradient(curr_node);
		switch(curr_node->op_type) {
			case OP_NONE : {
				break;
			}
			case OP_ADD : {
				node->grad += curr_node->grad;
				break;
			}
			case OP_SUBTRACT : {
				if(curr_node->inputs[0] == node)
					node->grad += curr_node->grad;
				else {
					node->grad -= curr_node->grad;
				}
				break;
			}
			case OP_MUL2 : {
				if(curr_node->inputs[0] == node)
					node->grad += curr_node->grad * curr_node->inputs[1]->value;
				else {
					node->grad += curr_node->grad * curr_node->inputs[0]->value;
				}
				break;
			}
			case OP_RELU : {
				node->grad += (curr_node->value > 0.0) ? curr_node->grad : 0.0;
				break;
			}
		}
	}
}

/* This function calculates the value of a node, by 
 * DFS exploration of the computation graph. It saves each
 * value it calculates. It uses node->visited and modifies it.*/
double calculate(struct Node *node) {
	if(node->visited) return node->value;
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
	node->visited = 1;
	return node->value;
}

/* A one parameter linear regression model trying
 * to predict the values of a line. */
int main(void) {
	struct Node x, weight, bias, mul, predict, actual, diff, loss;
	init_par(&x, 0.0);
	init_par(&weight, 1.0);
	init_par(&bias, 0.0);
	init_mul2(&mul, &x, &weight);
	init_add(&predict, 2, &mul, &bias);
	init_par(&actual, 0.0);
	init_diff(&diff, &predict, &actual);
	init_mul2(&loss, &diff, &diff);
	for(int i = 0; i < 100000; i++) {
		double val = (i % 41 + i % 13 + i / 301) % 50 / 34.452 + (i % 11 + i % 511) / 712.352;
		x.grad = 0.0; weight.grad = 0.0; bias.grad = 0.0; mul.grad = 0.0; predict.grad = 0.0; actual.grad = 0.0; diff.grad = 0.0; loss.grad = 0.0;
		x.visited = 0; weight.visited = 0; bias.visited = 0; mul.visited = 0; predict.visited = 0; actual.visited = 0; diff.visited = 0; loss.visited = 0;
		x.value = val;
		actual.value = val * 0.781156 + 0.45825;
		calculate(&loss);
		x.visited = 0; weight.visited = 0; bias.visited = 0; mul.visited = 0; predict.visited = 0; actual.visited = 0; diff.visited = 0; loss.visited = 0;
		compute_gradient(&weight);
		compute_gradient(&bias);
		weight.value -= weight.grad * 0.001;
		bias.value -= bias.grad * 0.01;
		if(i % 1000 == 0) printf("weight: %lf, bias: %lf\n", weight.value, bias.value); 
	}
	free_node(&x); free_node(&weight); free_node(&bias); free_node(&mul); free_node(&predict); free_node(&actual); free_node(&diff); free_node(&loss);
	return 0;
}
