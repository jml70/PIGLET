function fitMeanFlow(obj, lambda)
    % fitMeanFlow Fit the mean flow using ridge regression
    % 
    %   fitMeanFlow(obj, lambda) fits the mean flow using ridge regression
    %   with regularization parameter lambda.
    % 
    %   if lambda is not specified, a value is used which ensures numerical
    %   stability when solving the normal equations.
    %
    % Inputs:
    %   obj     IncompressibleGP object
    %   lambda  (optional) regularization parameter for ridge regression
    %
    % Outputs:
    %   obj     IncompressibleGP object with updated meanWeights property
    arguments
        obj     (1,1) IncompressibleGP
        lambda  (1,1) double = 1e-6
    end

    n_t = numel(obj.dataX); % number of time steps
    M   = size(obj.centers, 2); % number of RBF kernel centers
    if isempty(obj.dataX) || isempty(obj.dataV)
        error('No training data available. Please add data using addTrainingData method.');
    end

    %% Construct the normal matrix equations
    CtC     = zeros(3*M, 3*M);
    CtV     = zeros(3*M, 1);
    for t = 1 : n_t
        Phi_t   = obj.designMatrix(obj.dataX{t}); % [3N_t x 3M]
        CtC     = CtC + Phi_t' * Phi_t; % accumulate normal matrix
        CtV     = CtV + Phi_t' * obj.dataV{t}(:); % accumulate right-hand side
    end

    %% Solve for mean weights
    % if no regularisation factor is applied, estimate one based on 
    % the condition number of CtC
    maxeig  = eigs(CtC, 1, 'largestabs');
    if isempty(lambda)
        lambda = maxeig * 1e-10; % gives a condition number of 1e10
    end
    % Tikhonov regularization
    CtC     = CtC + lambda * speye(3*M); 
    % Ridge regression to solve for mean weights
    obj.meanWeights = CtC \ CtV; % [3M x 1]
end