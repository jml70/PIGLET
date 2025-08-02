#include "mex.h"
#include <gsl/gsl_math.h>
#include <gsl/gsl_bspline.h> // uses GSL 2.6 bspline library
#include <gsl/gsl_vector.h>
#include <algorithm>
using namespace std;

// The gateway function
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
	// Check for proper number of arguments
	if (nrhs < 3)
	{
		mexErrMsgIdAndTxt("MATLAB:mexFunction:invalidNumInputs", "Three inputs required.");
	}
	if (nlhs != 1)
	{
		mexErrMsgIdAndTxt("MATLAB:mexFunction:invalidNumOutputs", "One output required.");
	}

	// Input: knot sequence (vector)
	double *breaks = mxGetPr(prhs[0]);
	size_t n_breaks = mxGetNumberOfElements(prhs[0]);

	// Input: degree of the spline (scalar)
	int k = static_cast<int>(mxGetScalar(prhs[1]));

	// Input: evaluation points (vector)
	double *x = mxGetPr(prhs[2]);
	size_t n_x = mxGetNumberOfElements(prhs[2]);

	// Optional input: derivative order
	int nderiv = 0;
	if (nrhs >= 4)
	{
		nderiv = static_cast<int>(mxGetScalar(prhs[3]));
		nderiv = min(nderiv, k - 1); // highest order derivative
		nderiv = max(nderiv, 0);
	}

	// Create the output matrix
	size_t n_basis = n_breaks + k - 2;
	plhs[0] = mxCreateSparse(n_basis, n_x, n_x*k, mxREAL);
	double *Bdata = mxGetPr(plhs[0]);
	mwIndex *irs = mxGetIr(plhs[0]);
	mwIndex *jcs = mxGetJc(plhs[0]);

    // check size of x
    if(n_x < 1)
        return;

	#pragma omp parallel \
	shared(n_breaks, n_basis, k, nderiv, x, n_x, breaks, Bdata, irs, jcs) \
	default(none)
	{
		// Initialize GSL objects
		gsl_bspline_workspace *bw = gsl_bspline_alloc(k, n_breaks);
		gsl_vector *gsl_breaks = gsl_vector_alloc(n_breaks);
		gsl_vector *gsl_B = gsl_vector_alloc(k);
		gsl_matrix *gsl_dB = gsl_matrix_alloc(k, nderiv + 1);

		// Copy knot values into gsl_vector
		for (int i = 0; i < n_breaks; ++i)
		{
			gsl_vector_set(gsl_breaks, i, breaks[i]);
		}
		// Set breakpoints
		gsl_bspline_knots(gsl_breaks, bw);

		// Evaluate basis functions at each x
		size_t istart, iend;
		#pragma omp for
		for (int i = 0; i < n_x; ++i)
		{
			// check x is in valid range
			if (x[i] < breaks[0] || x[i] > breaks[n_breaks - 1])
			{
				jcs[i] = i*k;
				for (int j = 0;j < k;++j)
				{
					Bdata[i*k+j] = 0;
				}
				continue;
			}

			// evaluate bspline
			if (nderiv == 0)
			{
				gsl_bspline_eval_nonzero(x[i], gsl_B, &istart, &iend, bw);
			}
			else
			{
				gsl_bspline_deriv_eval_nonzero(x[i], nderiv, gsl_dB, &istart, &iend, bw);
			}

			// Copy results to output matrix
			jcs[i] = i*k;
			for (int j = 0; j < iend-istart+1; ++j)
			{
				if (nderiv == 0)
				{
					Bdata[i*k+j] = gsl_vector_get(gsl_B, j);
				}
				else
				{
					Bdata[i*k+j] = gsl_matrix_get(gsl_dB, j, nderiv);
				}
				irs[i*k+j] = j + istart;
			}
		}
		jcs[n_x] = n_x*k;

		// Free GSL objects
		gsl_bspline_free(bw);
		gsl_vector_free(gsl_breaks);
		gsl_vector_free(gsl_B);
		gsl_matrix_free(gsl_dB);
	} // end omp parallel

}