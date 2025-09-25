function obj = train(obj, options)
    % train() 
    % Optimizes kernel hyperparameters (L_w and noiseVariance) to find 
    % maximum likelihood estimate of hyperparameters
    %
    % Uses L-BFGS-B algorithm via lbfgsb function
    %
    % Optional input arguments (passed as name-value pairs):
    %   noiseVariance0  - Initial guess for noise variance (default: 0.1^2)
    %   weightVariance0 - Initial guess for weight variance (default: 1.0)
    %   maxIts          - Maximum number of iterations (default: 1000)
    %   maxTot          - Maximum total number of function evaluations (default: 5000)
    %   printEvery      - Print progress every N iterations (default: 1)
    %   factr           - L-BFGS-B convergence tolerance (default: 1.0e7)
    %   pgtol           - L-BFGS-B projected gradient tolerance (default: 1.0e-5)
    %   m               - Number of corrections to approximate the inverse Hessian (default: 5
    %   logfile         - Log file name (default: 'lbfgsb.log')
    %   fid             - File ID for output (default: 1, i.e., standard output)
    
    arguments
        obj     (1,1) IncompressibleGP
        options.noiseVariance0  (1,1) double {mustBeNonnegative} = 0.1^2
        options.weightVariance0 (1,1) double {mustBePositive} = 1.0
        options.maxIts          (1,1) double {mustBePositive} = 1000
        options.maxTot          (1,1) double {mustBePositive} = 5000
        options.printEvery      (1,1) double {mustBeNonnegative} = 1
        options.factr           (1,1) double {mustBePositive} = 1.0e7
        options.pgtol           (1,1) double {mustBeNonnegative} = 1.0e-5
        options.m               (1,1) double {mustBePositive} = 5
        options.logfile         (1,1) string = "lbfgsb.log"
        options.fid             (1,1) double {mustBeInteger} = 1
    end

    %% sanity check: make sure we have data and RBF centers defined
    if isempty(obj.dataX)
        error('No training data added. Use addTrainingData first.');
    end
    if isempty(obj.centers)
        error('RBF kernel centers not defined. Please provide centers to the constructor.');
    end

    %% sizes of stuff
    M   = size(obj.centers, 2); % Number of centers
    MD  = M * obj.spatialDimension;
    % Number of elements in L_w (lower triangular of 3M x 3M matrix)
    num_L_elements = MD * (MD + 1) / 2;
    % Total number of hyperparameters: num_L_elements + 1 (for sigma_eta_sq)
    n_hyper = num_L_elements + 1;

    %% define initial guess
    % Initial guess for hyperparameters
    x0 = zeros(n_hyper, 1);

    % Initial guess for L_w elements (diagonal)
    L_w_initial = sqrt(opts.weightVariance0) * eye(MD);

    % Convert initial L_w to vector form for x0
    x0(1:end-1) = obj.cholToVector(L_w_initial);

    % Initial guess for log(sigma_eta_sq)
    x0(end) = log(opts.noiseVariance0);

    % bounds on hyperparameters
    % no bound on log noise variance
    % entries on the diagonal of L_w must be positive
    L_w_diags = find(L_w_initial); 
    lb = -inf(n_hyper, 1);
    ub = inf(n_hyper, 1);
    lb(L_w_diags) = 0; % lower bound on diagonal elements

    fprintf('Starting L-BFGS-B optimization...\n');

    %% Pass only L-BFGS-B specific options to the optimizer
    lbfgsb_opts             = struct();
    lbfgsb_opts.x0          = x0;
    lbfgsb_opts.maxIts      = options.maxIts;
    lbfgsb_opts.maxTot      = options.maxTot;
    lbfgsb_opts.printEvery  = options.printEvery;
    lbfgsb_opts.factr       = options.factr;
    lbfgsb_opts.pgtol       = options.pgtol;
    lbfgsb_opts.m           = options.m;
    lbfgsb_opts.logfile     = options.logfile;
    lbfgsb_opts.fid         = options.fid;

    [x_opt, ~, info] = lbfgsb(@(x) obj.trainingObjective(x), lb, ub, lbfgsb_opts);

    % Store optimized hyperparameters
    obj.noiseVariance   = exp(x_opt(end));
    obj.L_w             = obj.vectorToChol(x_opt(1:end-1));
    obj.modelEpoch      = obj.modelEpoch + info.totalIterations;

    fprintf('Optimization complete.\n');
    disp(info);
    fprintf('Optimized noise variance: %f\n', obj.noiseVariance);
end