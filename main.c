#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <time.h>
#include <stdbool.h>

struct Matrix {
	double *cells;
	size_t rows;
	size_t cols;
};

double *get_cell(struct Matrix *m, size_t row, size_t col) {
	if(row >= m->rows || col >= m->cols) return NULL;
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
	OP_SUM, 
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

void init_sum(struct Node *node, size_t count, ...) {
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
	node->op_type = OP_SUM; 

}
 
void init_sum_from_array(struct Node *node, size_t count, struct Node **args) { 
	node->grad = 0.0;
	node->visited = 0;
	node->num_forward_nodes = 0;
	node->forward_nodes = NULL;

	node->num_inputs = count;
	node->inputs = malloc(count * sizeof(struct Node*));
	for(size_t i = 0; i < count; i++) {
		node->inputs[i] = args[i];
		struct Node *par = node->inputs[i];
		par->num_forward_nodes++;
		par->forward_nodes = realloc(par->forward_nodes, par->num_forward_nodes * sizeof(struct Node*));
		par->forward_nodes[par->num_forward_nodes - 1] = node;
	}
	node->value = 0.0;
	node->op_type = OP_SUM;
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
		return;
	}
	for(size_t i = 0; i < node->num_forward_nodes; i++) {
		struct Node *curr_node = node->forward_nodes[i];
		compute_gradient(curr_node);
		switch(curr_node->op_type) {
			case OP_NONE : {
				break;
			}
			case OP_SUM : {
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
		case OP_SUM : {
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

int main(void) {
	srand(time(NULL));
	size_t NUM_LAYERS = 4;
	size_t SHAPE[] = {3, 8, 8, 1};
	size_t num_neurons = SHAPE[0];
	size_t num_biases = 0;
	size_t num_weights = 0;
	size_t num_muls = 0;
	size_t num_sums = 0;

	for(size_t i = 1; i < NUM_LAYERS; i++) {
		// neurons
		num_neurons += SHAPE[i];
		// weights
		num_weights += SHAPE[i] * SHAPE[i - 1];
		// biases 
		num_biases += SHAPE[i];
		// muls (value * weight)
		num_muls += SHAPE[i] * SHAPE[i - 1];
		// sums (muls + bias)
		num_sums += SHAPE[i];
	}
	num_sums -= SHAPE[NUM_LAYERS - 1];
	
	struct Node neurons[num_neurons]; size_t neurons_index = 0;
	struct Node weights[num_weights]; size_t weights_index = 0;
	struct Node biases[num_biases]; size_t biases_index = 0;
	struct Node muls[num_muls]; size_t muls_index = 0;
	struct Node sums[num_sums]; size_t sums_index = 0;
	
	// create computational graph
	for(size_t i = 0; i < SHAPE[0]; i++) {
		init_par(&neurons[neurons_index++], 0.0); 
	}
	size_t prev_start = 0;
	for(size_t i = 1; i < NUM_LAYERS; i++) {
		size_t curr_start = neurons_index;
		for(size_t j = 0; j < SHAPE[i]; j++) {
			// init weights and muls
			for(size_t k = 0; k < SHAPE[i - 1]; k++) {
				init_par(&weights[weights_index++], ((double)rand() / RAND_MAX) * 2.0 - 1.0);
				init_mul2(&muls[muls_index++], &neurons[prev_start + k], &weights[weights_index - 1]);
			}
			// init biases
			init_par(&biases[biases_index++], 0.0);
			// init sum
			struct Node *args[SHAPE[i - 1] + 1];
			for(size_t k = 0; k < SHAPE[i - 1]; k++) {
				args[k] = &muls[muls_index - SHAPE[i - 1] + k];
			}
			args[SHAPE[i - 1]] = &biases[biases_index - 1];
			if(i < (NUM_LAYERS - 1)) {
				init_sum_from_array(&sums[sums_index++], SHAPE[i - 1] + 1, args);
				// next layer
				init_relu(&neurons[neurons_index++], &sums[sums_index - 1]);
			} else {
				// last layer is kept linear
				init_sum_from_array(&neurons[neurons_index++], SHAPE[i - 1] + 1, args);
			}
		}
		prev_start = curr_start;
	}
	
	// loss calculation nodes
	struct Node actual;
	struct Node diff;
	struct Node loss;
	init_par(&actual, 0.0);
	init_diff(&diff, &actual, &neurons[neurons_index - 1]);
	init_mul2(&loss, &diff, &diff);

	// training
	for(size_t i = 0; i < 10000; i++) {
		// the function we want the nn to learn
		double x_1 = ((double)rand() / RAND_MAX) * 4.0 - 2.0;	
		double x_2 = ((double)rand() / RAND_MAX) * 4.0 - 2.0;	
		double x_3 = ((double)rand() / RAND_MAX) * 4.0 - 2.0;
		double y = x_1 * x_2 + x_3 - x_1 * x_3 / 1.823 - 0.234;

		// change visited and grad to 0
		for(size_t j = 0; j < num_neurons; j++) {
			neurons[j].visited = 0;
			neurons[j].grad = 0.0;	
		}
		for(size_t j = 0; j < num_weights; j++) {
			weights[j].visited = 0;
			weights[j].grad = 0.0;	
		}
		for(size_t j = 0; j < num_biases; j++) {
			biases[j].visited = 0;
			biases[j].grad = 0.0;	
		}
		for(size_t j = 0; j < num_muls; j++) {
			muls[j].visited = 0;
			muls[j].grad = 0.0;	
		}
		for(size_t j = 0; j < num_sums; j++) {
			sums[j].visited = 0;
			sums[j].grad = 0.0;	
		}

		actual.visited = 0; actual.grad = 0.0;
		diff.visited = 0; diff.grad = 0.0;
		loss.visited = 0; loss.grad = 0.0;
		
		// calculate the loss
		actual.value = y;
		neurons[0].value = x_1;
		neurons[1].value = x_2;
		neurons[2].value = x_3;
		calculate(&loss);
		
		// change visited to 0
		for(size_t j = 0; j < num_neurons; j++) {
			neurons[j].visited = 0;
		}
		for(size_t j = 0; j < num_weights; j++) {
			weights[j].visited = 0;
		}
		for(size_t j = 0; j < num_biases; j++) {
			biases[j].visited = 0;
		}
		for(size_t j = 0; j < num_muls; j++) {
			muls[j].visited = 0;
		}
		for(size_t j = 0; j < num_sums; j++) {
			sums[j].visited = 0;
		}
		actual.visited = 0; actual.grad = 0.0;
		diff.visited = 0; diff.grad = 0.0;
		loss.visited = 0; loss.grad = 0.0;

		// compute gradients
		loss.grad = 1.0;
		for(size_t j = 0; j < num_weights; j++) {
			compute_gradient(&weights[j]);
		}
		for(size_t j = 0; j < num_biases; j++) {
			compute_gradient(&biases[j]);
		}

		// update parameters
		for(size_t j = 0; j < num_weights; j++) {
			weights[j].value -= weights[j].grad * 0.001;
		}
		for(size_t j = 0; j < num_biases; j++) {
			biases[j].value -= biases[j].grad * 0.001;
		}
		if(i % 100 == 0) printf("loss: %lf\n", loss.value);
	}

	// free memory
	for(size_t i = 0; i < num_neurons; i++) {
		free_node(&neurons[i]);
	}
	for(size_t i = 0; i < num_weights; i++) {
		free_node(&weights[i]);
	}
	for(size_t i = 0; i < num_muls; i++) {
		free_node(&muls[i]);
	}
	for(size_t i = 0; i < num_sums; i++) {
		free_node(&sums[i]);
	}
	for(size_t i = 0; i < num_biases; i++) {
		free_node(&biases[i]);
	}
	free_node(&actual);
	free_node(&diff);
	free_node(&loss);

	return 0;
}
