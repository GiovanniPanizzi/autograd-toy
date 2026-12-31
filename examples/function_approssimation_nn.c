#include <stdio.h>
#define AUTOGRAD_TOY_IMPLEMENTATION
#include "../autogradtoy.h"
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
	for(size_t i = 0; i < 100000; i++) {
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
