#ifndef AUTOGRAD_TOY_H
#define AUTOGRAD_TOY_H

#include <stdlib.h>
#include <stdarg.h>
#include <time.h>
#include <stdbool.h>
#include <math.h>

/* --------------- DEFINITIONS --------------- */
struct Matrix {
	double *cells;
	size_t rows;
	size_t cols;
};

double *get_cell(struct Matrix *m, size_t row, size_t col);

void mul(struct Matrix* first, struct Matrix* second, struct Matrix* result);

/* This enum is used to know what type
 * of operation a computation Node represents */
enum OperationType {
	OP_NONE,
	OP_SUM, 
	OP_DIFF, 
	OP_MUL2, 
	OP_RELU,
	OP_EXP,
	OP_POW_CONST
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
	double constant;
	double value;
	double grad;
	enum OperationType op_type;
	bool visited;
};

/* These functions are used to initialize 
 * computation nodes and update the topology.*/
void init_par(struct Node *node, double value);
void init_sum(struct Node *node, size_t count, ...);
void init_sum_from_array(struct Node *node, size_t count, struct Node **args);
void init_diff(struct Node *node, struct Node *first_par, struct Node *second_par);
void init_mul2(struct Node *node, struct Node *first_par, struct Node *second_par);
void init_relu(struct Node *node, struct Node *par);
void init_exp(struct Node *node, struct Node *par);
void init_pow_const(struct Node *node, struct Node *par, double constant);

/* function used to free node memory */
void free_node(struct Node *node);

/* This function takes a node and it calculates its
 * gradient based on the outputs it finds, via a
 * DFS exploration. It uses node->visited and modifies it.*/
void compute_gradient(struct Node *node);

/* This function calculates the value of a node, by 
 * DFS exploration of the computation graph. It saves each
 * value it calculates. It uses node->visited and modifies it.*/
double calculate(struct Node *node);
#endif


/* --------------- IMPLEMENTATIONS --------------- */

#ifdef AUTOGRAD_TOY_IMPLEMENTATION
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
	node->op_type = OP_DIFF;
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

void init_exp(struct Node *node, struct Node *par) {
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
	node->op_type = OP_EXP;
}

void init_pow_const(struct Node *node, struct Node *par, double constant) {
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
	
	node->constant = constant;
	node->value = 0.0;
	node->op_type = OP_POW_CONST;

}

void free_node(struct Node *node) {
	if(node == NULL) return;
	node->num_inputs = 0;
	if(node->inputs != NULL) free(node->inputs);
	node->num_forward_nodes = 0;
	if(node->forward_nodes != NULL) free(node->forward_nodes);
}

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
			case OP_DIFF : {
				if(curr_node->inputs[0] == node) {
					if(curr_node->inputs[1] == node) {
						i++;
						break;
					}
					node->grad += curr_node->grad;
				} else {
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
			case OP_EXP : {
				node->grad += curr_node->grad * exp(node->inputs[0]->value);
				break;
			}
			case OP_POW_CONST : {
				node->grad += curr_node->grad * curr_node->constant * pow(node->value, curr_node->constant - 1.0);
				break;
			}
		}
	}
}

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
		case OP_DIFF : {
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
		case OP_EXP : {
			node->value = exp(calculate(node->inputs[0]));
			break;
		}
		case OP_POW_CONST : {
			node->value = pow(calculate(node->inputs[0]), node->constant);
			break;
		}
	}
	node->visited = 1;
	return node->value;
}
#endif
