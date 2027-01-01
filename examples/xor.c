#include <stdio.h>
#define AUTOGRAD_TOY_IMPLEMENTATION
#include "../autogradtoy.h"
int main(void) {
	srand(time(NULL));
	size_t NUM_LAYERS = 3;
	size_t SHAPE[] = {2, 4, 2};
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
	
	// training
	for(size_t i = 0; i < 100000; i++) {
		double x_1 = ((double)rand() / RAND_MAX) * 20.0 - 10.0;
		double x_2 = ((double)rand() / RAND_MAX) * 20.0 - 10.0;
 
		size_t class = (x_1 > 0.0) != (x_2 > 0.0);
		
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
		
		// calculate prediction
		neurons[0].value = x_1;
		neurons[1].value = x_2;
	
		double max_logit = -1e30;
		for(size_t j = 0; j < SHAPE[NUM_LAYERS - 1]; j++) {
			double z = calculate(&neurons[prev_start + j]);
			if(z > max_logit) max_logit = z;
		}
		
		// softmax
		double probs[SHAPE[NUM_LAYERS - 1]];
		double sum_exp = 0.0;
		for(size_t j = 0; j < SHAPE[NUM_LAYERS - 1]; j++) {
			probs[j] = exp(neurons[prev_start + j].value - max_logit);
			sum_exp += probs[j];
		}
		for(size_t j = 0; j < SHAPE[NUM_LAYERS - 1]; j++) {
			probs[j] /= sum_exp;
		}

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

		// calculate loss
		for(size_t j = 0; j < SHAPE[NUM_LAYERS - 1]; j++) {
			double y_j = (j == class) ? 1.0 : 0.0;
			neurons[prev_start + j].grad = probs[j] - y_j;
		}

		// compute gradients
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
		if(i % 100 == 0) printf("Class prob: %lf\n", probs[class]);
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

	return 0;
}
