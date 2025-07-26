classdef BlobGP < handle
    properties
        kernelScale       % Length scale
        noiseVariance     % Noise variance
        centers           % [3 x M] kernel centers
        L_w               % Lower Cholesky factor of prior covariance (3M x 3M)
        D_out = 3         % Output dimensionality
        dataX = {}        % Cell array of positions (3 x N_t)
        dataV = {}        % Cell array of velocities (3 x N_t)
        total_fit_iters = 0   % Total number of EM iterations
        useGPU          (1,1) logical = false % use GPU acceleration
        verbose         (1,1) logical = false; % enable verbose output for debugging
    end

    methods
        function obj = BlobGP(centers, ell, sigma2)
            obj.centers = centers;          % [3 x M]
            obj.kernelScale = ell;
            obj.noiseVariance = sigma2;
            M = size(centers, 2);
            obj.L_w = eye(obj.D_out * M);   % Initial Cholesky factor
        end

        function obj = addTrainingData(obj, X, V)
            % Add training data (X, V): both are 3 x N matrices
            obj.dataX{end+1} = X;
            obj.dataV{end+1} = V;
        end

        %{
        function Phi = computeDesignMatrix(obj, X)
            % X: [3 x N] input positions
            % Returns Phi: [3N x 3M] design matrix
            N       = size(X, 2);
            M       = size(obj.centers, 2);
            dists   = sum((reshape(X,3,1,N) - reshape(obj.centers,3,M,1)).^2, 1); % [1 x M x N]
            dists   = reshape(sum(dists,1), M, N); % [M x N]
            phi     = exp(-0.5 * dists / obj.ell^2)'; % [N x M]
            Phi     = kron(eye(obj.D_out), phi);      % [3N x 3M]
        end
        %}
        function Phi = computeDesignMatrix(obj, X)
            % X: [3 x N] query points
            % Returns Phi: [3N x 3M] block design matrix using solenoidal RBF
        
            [~, N] = size(X);
            [~, M] = size(obj.centers);
            ell2 = obj.kernelScale^2;
        
            % Compute displacements between all query points and centers
            Xq = permute(X, [1, 3, 2]);            % [3 x 1 x N]
            Xc = obj.centers;                      % [3 x M x 1]
            R = Xq - Xc;                           % [3 x M x N]
        
            r2 = sum(R.^2, 1);                     % [1 x M x N]
            f = exp(-0.5 * r2 / ell2);             % [1 x M x N]
            g = f .* (1 - 0.5 * r2 / ell2);        % [1 x M x N]
            
            % Compute unit vectors e = r / |r| (handle r = 0 carefully)
            e = R ./ sqrt(r2 + 1e-12);             % [3 x M x N]
        
            % Compute e*e^T
            e    = reshape(e, [3 1 M N]); 
            e_eT = pagemtimes(e, 'none', e, 'transpose');    % [3 x 3 x M x N]
            
            % Compute kernel tensor blocks: K = A + B
            Phi = shiftdim(f-g,-1).*e_eT ...
                + shiftdim(g,-1).*eye(3);        % [3 x 3 x M x N]
        
            % Rearrange Phi and reshape into design matrix
            Phi = permute(Phi, [2 4 1 3]);                   % [3 x N x 3 x M]
            Phi = reshape(Phi, 3*N, 3*M);                    % [3N x 3M]
        end

        function initialiseKernel(obj, targetVariance)
            % initialise the covariance model for Sigma_w
            % using a white noise field with variance targetVariance

            % pick a point at the center of the domain
            centroid= mean(obj.centers, 2);
            M       = size(obj.centers, 2);
            obj.L_w = eye(obj.D_out * M);
            K00     = obj.kernelCovariance(centroid, centroid);
            scale   = targetVariance / mean(diag(K00));
            obj.L_w = obj.L_w * sqrt(scale);
        end

        function K = kernelCovariance(obj, X1, X2)
            % Compute kernel covariance: Phi1 * Sigma_w * Phi2'
            % X1, X2: [3 x N1], [3 x N2]
            Phi1    = obj.computeDesignMatrix(X1);    % [3N1 x 3M]
            Phi2    = obj.computeDesignMatrix(X2);    % [3N2 x 3M]
            K       = (Phi1 * obj.L_w) * (obj.L_w' * Phi2');   % [3N1 x 3N2]
        end

        function [u_post] = predict(obj, X_test, X, V)
            % [u_post, u_var] = predict(X_test, X, V)
            % Predict output at new test locations X_test [3 x N]
            % given noisy input targets V at M input points X [3 x M]
            arguments
                obj     (1,1) BlobGP
                X_test  (3,:)
                X       (3,:)
                V       (3,:)
            end

            %% sanity check size of input
            N               = size(X_test, 2);
            P               = size(X, 2);
            assert(size(V,2) == P);

            %% evaluate kernel
            fprintf('      computing %d x %d kernel for %d inputs ... ', 3*P, 3*P, P);
            t_build         = tic;
            % given input at locations [3 x M]
            Phi_input       = obj.computeDesignMatrix(X);  % [3N x 3P]
            y               = V(:);% vector of targets [3P x 1]

            % compute kernel
            Sigma_w         = obj.L_w * obj.L_w'; % prior covariance, [3M x 3M]
            Phi_L_w         = Phi_input * obj.L_w;
            K_yy            = Phi_L_w * Phi_L_w' + obj.noiseVariance * speye(3 * P);
            fprintf('took %0.1fs\n', toc(t_build));
            
            %% solve for posterior mean using Cholesky decomposition
            fprintf('      solving using Cholesky decomposition ... ');
            t_chol          = tic;
            [L_K, p]        = chol(K_yy, 'lower');
            if p > 0
                error('Cholesky decomposition of kernel failed. Try increasing noise variance or regularizing.');
            end
            
            alpha           = L_K' \ (L_K \ y); % alpha = K_yy \ v_vec
            mu_post         = Sigma_w * (Phi_input' * alpha);
            u_input         = Phi_input * mu_post;
            epsilon         = y - u_input;
            fprintf('took %0.1fs\n', toc(t_chol));
            fprintf('      rms noise: %g\n', rms(epsilon));

            %% evaluate distribution at test points
            fprintf('      evaluating model at test points ... ');
            t_query         = tic;
            chunksize       = 20;
            n_chunk         = ceil(N/chunksize);
            u_post          = cell(n_chunk, 1);
            parfor cidx = 1 : n_chunk
                n0              = 1 + (cidx-1)*chunksize;
                nrange          = n0 : min(N, n0+chunksize-1);
                Phi_test        = obj.computeDesignMatrix(X_test(:,nrange)); 
                u_vec           = Phi_test * mu_post;
                u_post{cidx,1}  = u_vec; 
            end
            u_post          = cell2mat(u_post);
            u_post          = reshape(u_post, [3 N]);
            fprintf('took %0.1fs\n', toc(t_query));
        end

        function trainEM(obj, num_iters)
            % Train prior covariance using EM
            T = numel(obj.dataX);
            M = size(obj.centers, 2);
            D = obj.D_out * M;

            for iter = 1:num_iters
                %% initialise and get covariance prior
                Sigma_acc       = zeros(D);
                L_w             = obj.L_w;
                Sigma_w         = L_w * L_w';
                noise_acc       = 0;
                
                %% accumulate avg. posterior over datasets
                for t = 1:T
                    X_t         = obj.dataX{t};      % [3 x N_t]
                    V_t         = obj.dataV{t};      % [3 x N_t]
                    N_t         = size(X_t, 2);
                    v_vec       = V_t(:);          % [3N x 1]
                    Phi         = obj.computeDesignMatrix(X_t); % [3N x 3M]

                    Phi_L_w     = Phi * L_w;

                    %A = Phi * Sigma_w * Phi' + obj.sigma2 * speye(3 * N_t);
                    K           = Phi_L_w * Phi_L_w' + obj.noiseVariance * speye(3 * N_t);

                    [L_K, p] = chol(K, 'lower');
                    if p > 0
                        error('Cholesky decomposition of A failed. Try increasing noise variance or regularizing.');
                    end 

                    alpha       = L_K' \ (L_K \ v_vec); % K^-1 v
                    %mu_post     = Sigma_w * (Phi' * alpha); % = L_w * L_w' * Phi' * alpha
                    mu_post     = L_w * (Phi_L_w' * alpha);

                    % estimate distribution of noise using leave-one-out
                    % cross-validation Equation 5.12 of Rasmussen
                    K_inv       = L_K' \ (L_K \ eye(3*M));
                    loocv_var   = 1 ./ diag(K_inv);
                    loocv_mu    = v_vec - alpha .* loocv_var;

                    %temp = L_A \ (Phi * L_w);
                    %Sigma_post = Sigma_w - (L_w * (temp' * temp) * L_w');
                    temp        = (L_K \ Phi_L_w) * L_w';
                    Sigma_post  = Sigma_w - temp' * temp;
                    Sigma_acc   = Sigma_acc + mu_post * mu_post' + Sigma_post;
                    noise_acc   = noise_acc + mean(loocv_mu.^2 + loocv_var);
                end

                %% assign new prior
                Sigma_w_new = Sigma_acc / T;
                sigma2_new  = noise_acc / T;

                [obj.L_w, p] = chol(Sigma_w_new, 'lower');
                if p > 0
                    error('Cholesky decomposition of Sigma_w failed. Check if Sigma_w is positive definite.');
                end
                %obj.sigma2  = sigma2_new;
                obj.total_fit_iters = obj.total_fit_iters + 1;
                fprintf("EM iter %d (total: %d): sigma^2 = %.3g trace(Sigma_w) = %.3g\n", ...
                        iter, obj.total_fit_iters, sigma2_new, trace(Sigma_w_new));
            end
        end
        
        function obj = train(obj, varargin)
            % TRAIN Optimizes hyperparameters (L_w and sigma_eta_sq) using L-BFGS-B.
            % Optional:
            %   'x0_noise_var', 0.1^2,   % Initial guess for noise variance
            %   'x0_weight_var', 1.0,    % Initial guess for diagonal elements of L_w (squared)
            %   'maxIts', 1000,          % Max iterations
            %   'maxTot', 5000,          % Max total evaluations
            %   'printEvery', 10,        % Print progress every N iterations
            %   'factr', 1.0e7,          % Stopping criterion (optimality tolerance)
            %   'pgtol', 1.0e-5,         % Stopping criterion (projected gradient tolerance)
            %   'm', 5,                  % Number of corrections to approximate Hessian
            %   'logfile', 'lbfgsb.log', % Log file for L-BFGS-B output
            %   'fid', 1                 % File ID for output (1 for console)

            if isempty(obj.dataX)
                error('No training data added. Use addTrainingData first.');
            end
            if isempty(obj.centers)
                error('Kernel centers not defined. Please provide centers to the constructor.');
            end

            M = size(obj.centers, 2); % Number of centers
            MD = M * obj.D_out;
            
            % Number of elements in L_w (lower triangular of 3M x 3M matrix)
            num_L_elements = MD * (MD + 1) / 2;
            
            % Total number of hyperparameters: num_L_elements + 1 (for sigma_eta_sq)
            num_hyperparams = num_L_elements + 1;

            % Default L-BFGS-B options
            opts = struct(...
                'x0_noise_var', 0.1^2, ...
                'x0_weight_var', 1.0, ...
                'maxIts', 1000, ...
                'maxTot', 5000, ...
                'printEvery', 10, ...
                'factr', 1.0e7, ...
                'pgtol', 1.0e-5, ...
                'm', 5, ...
                'logfile', 'lbfgsb.log', ...
                'fid', 1 ...
            );
            
            % Parse optional inputs to override default opts
            p = inputParser;
            p.KeepUnmatched = true; % Allow lbfgsb specific options to pass through
            addParameter(p, 'x0_noise_var', opts.x0_noise_var);
            addParameter(p, 'x0_weight_var', opts.x0_weight_var);
            addParameter(p, 'maxIts', opts.maxIts);
            addParameter(p, 'maxTot', opts.maxTot);
            addParameter(p, 'printEvery', opts.printEvery);
            addParameter(p, 'factr', opts.factr);
            addParameter(p, 'pgtol', opts.pgtol);
            addParameter(p, 'm', opts.m);
            addParameter(p, 'logfile', opts.logfile);
            addParameter(p, 'fid', opts.fid);
            parse(p, varargin{:});
            opts_parsed = p.Results;

            % Initial guess for hyperparameters
            x0 = zeros(num_hyperparams, 1);
            
            % Initial guess for L_w elements (diagonal)
            diag_val = sqrt(opts_parsed.x0_weight_var);
            L_w_initial = diag_val * eye(MD);
            
            % Convert initial L_w to vector form for x0
            x0(1:end-1) = obj.cholToVector(L_w_initial);
            
            % Initial guess for log(sigma_eta_sq)
            x0(end) = log(opts_parsed.x0_noise_var);

            lb = -inf(num_hyperparams, 1);
            ub = inf(num_hyperparams, 1);
            
            fprintf('Starting L-BFGS-B optimization...\n');
            %fprintf('Initial NLL: %f\n', obj.trainingObjective(x0));
            
            % Pass only L-BFGS-B specific options to the optimizer
            lbfgsb_actual_opts = rmfield(opts_parsed, {'x0_noise_var', 'x0_weight_var'});
            % specfy initial condition
            lbfgsb_actual_opts.x0 = x0; 

            [x_opt, ~, info]    = lbfgsb(@(x) obj.trainingObjective(x), lb, ub, lbfgsb_actual_opts);
            
            % Store optimized hyperparameters
            obj.noiseVariance   = exp(x_opt(end));
            obj.L_w             = obj.vectorToChol(x_opt(1:end-1));
            obj.total_fit_iters = obj.total_fit_iters + info.totalIterations;
            
            fprintf('Optimization complete.\n');
            disp(info);
            fprintf('Optimized noise variance: %f\n', obj.noiseVariance);
        end

        %{
        function obj = trainDistributed(obj, varargin)
            % trainDistributed is a wrapper around train
            % to accelerate training with parallelisation using distributed
            % computing
            spmd
                trainedObj = [];
                if spmdIndex == 1
                    % master enters train routine
                    obj.train(varargin{:});
                    % when finished, tell workers to quit also
                    spmdSend(0, 2:spmdSize, 0); % tag 0 means quit
                    trainedObj = obj;
                else
                    % workers enter loop to process data
                    % tag != 1 means quit
                    [hyper,~,tag] = spmdReceive(1);% receive from master
                    while tag == 1
                        obj.trainingObjective(hyper);
                        [hyper,~,tag] = spmdReceive(1);
                    end
                    if tag ~= 0
                        warning('worker %d left with tag %d\n', spmdIndex, tag);
                    end
                end
            end
            %% update object with result from worker #1
            trainedObj          = trainedObj{1}; % Composite with results from SPMD workers
            obj.L_w             = trainedObj.L_w;
            obj.noiseVariance   = trainedObj.noiseVariance;
            obj.total_fit_iters = trainedObj.total_fit_iters;
        end
        %}

        function [nll, grad_nll] = trainingObjective(obj, hyperparams_vec)
            % trainingObjective Evaluates the negative log likelihood and its gradient.
            % This function is called by the optimizer.
            % The gradient returned is d(NLL)/d(hyperparams).

            %% support parallelisation if invoked with multiple spmd workers
            %{
            if spmdSize > 1 && spmdIndex == 1
                % delegate work to other workers
                spmdSend(hyperparams_vec, 2:spmdSize, 1);
            end
            %}

            %% initialise
            t_train             = tic;
            M                   = size(obj.centers, 2);
            MD                  = M * obj.D_out;
            T                   = length(obj.dataX);

            % get cholesky factor from model
            L_w                 = obj.vectorToChol(hyperparams_vec(1:end-1));
            % get noise from model vector
            log_sigma_eta_sq    = hyperparams_vec(end);
            sigma_eta_sq        = exp(log_sigma_eta_sq);
            
            %% enter parallel section
            spmd
                %% initialise sum
                grad_noise      = 0;
                grad_L_w_sum    = zeros(MD);
                nll             = 0;
                N_data          = 0;    
    
                %% get GPU device, if acceleration is enabled
                dev             = struct('AvailableMemory', nan);
                if obj.useGPU
                    gpuIndex    = mod(spmdIndex, gpuDeviceCount()) + 1;
                    dev         = gpuDevice(gpuIndex);
                    reset(dev);
                    obj.print_verbose('%.3f GB available on %d\n', dev.AvailableMemory/1e9, dev.Index);
                    L_w         = obj.toGPU(L_w);
                    obj.print_verbose('%.3f GB available on %d after allocating L_w\n', dev.AvailableMemory/1e9, dev.Index);
                end

                %% local loop accumulates 
                for t = spmdIndex : spmdSize : T % if not parallel, this is t=1:1:T
                    %% find design matrix
                    timer   = tic;
                    timer0  = tic;
                    X_t     = obj.dataX{t};
                    V_t     = obj.dataV{t}; 
                    N_t     = size(X_t,2);
                    y       = obj.toGPU(V_t(:)); % Column vector (3*N_t x 1)
                    N_y     = length(y);
    
                    % Compute Phi_t on-the-fly
                    Phi_t   = []; % clear existing GPU memory
                    Phi_t   = obj.computeDesignMatrix(X_t); % (N_vec_t x MD)
                    Phi_t   = obj.toGPU(Phi_t);
                    obj.print_verbose('   t=%d, computeDesignMatrix took %0.2fs (%.3f GB available)\n', t, toc(timer), dev.AvailableMemory/1e9);
                    
                    %% evaluate Kernel and solve its cholesky decomposition
                    timer   = tic;
                    %K_yy = Phi_t * Sigma_w * Phi_t' + sigma_eta_sq * speye(N_y);
                    K_yy    = Phi_t * L_w;
                    Phi_t   = obj.fromGPU(Phi_t); % we need this later, but have to save gpu memory
                    K_yy    = K_yy * K_yy';
                    ondiag  = find(eye(N_y));
                    K_yy(ondiag) = K_yy(ondiag) + sigma_eta_sq;
                    obj.print_verbose('   t=%d, kernel took %0.2fs\n', t, toc(timer));
                    
                    timer   = tic;
                    [L_K, p]= chol(K_yy, 'lower');
                    K_yy    = []; % clear K_yy in a parfor safe way
                    if p ~= 0
                        warning('Covariance matrix is not positive definite. Returning large NLL.');
                        nll = nll + inf;
                        continue;
                    end
                    obj.print_verbose('   t=%d, cholesky took %0.2fs (%.3f GB available)\n', t, toc(timer), dev.AvailableMemory/1e9);
                    
                    %% solve for log likelihood and its gradient
                    timer  = tic;
                    % solve for whitened observation
                    alpha           = L_K' \ (L_K \ y); % alpha = K^-1 y
                    log_det_K_yy    = 2 * sum(log(diag(L_K)));
    
                    % Negative Log Likelihood term
                    nll_t           = 0.5 * (y' * alpha + log_det_K_yy + N_y * log(2*pi));
                    nll             = nll + obj.fromGPU(nll_t);
                    N_data          = N_data + N_y;
                    y               = []; % clear in a parfor safe way
                    obj.print_verbose('   t=%d, objective took %0.2fs (%.3f GB available)\n', t, toc(timer), dev.AvailableMemory/1e9);
    
                    %% solve for gradient of objective
                    % only compute if requested
                    % Derivative of NLL w.r.t. hyperparameters:
                    % dNLL/dtheta = 0.5 * trace((alpha * alpha' - K_yy^-1) * dK_yy/dtheta)
                    timer       = tic;
    
                    % Gradient w.r.t. log_sigma_eta_sq
                    % dC_v/d(log_sigma_eta_sq) = sigma_eta_sq * I
                    %K_yy_inv    = L_K' \ inv(L_K);%L_K' \ (L_K \ eye(N_y));
                    %temp_matrix = (alpha * alpha' - K_yy_inv);
                    %trace_term  = trace(temp_matrix);
                    trace_aa        = norm(alpha, 'fro')^2;
                    trace_Kinv      = norm(inv(L_K), 'fro')^2;
                    trace_term      = trace_aa - trace_Kinv;
                    trace_term      = obj.fromGPU(trace_term);
                    grad_noise      = grad_noise + 0.5 * trace_term * sigma_eta_sq;
    
                    % Gradient w.r.t. L_w elements (vectorized)
                    % dNLL/dL_w (matrix form) = Phi_t' * temp_matrix * Phi_t * L_w
                    %grad_L_w_matrix = Phi_t' * temp_matrix * Phi_L_w;
                    % = Phi_t' * alpha * alpha' * Phi_t * L_w
                    % - Phi_t' * inv(L_K')*inv(L_K) * Phi_t * L_w
                    Phi_t           = obj.toGPU(Phi_t);
                    Phi_alpha       = Phi_t' * alpha;
                    alpha           = []; % clear in a parfor safe way
                    L_inv_Phi       = L_K \ Phi_t;
                    Phi_t           = []; % clear in a parfor safe way
                    L_K             = []; % clear L_K in a parfor safe way
                    grad_L_w_matrix = (Phi_alpha *Phi_alpha' - L_inv_Phi'*L_inv_Phi);
                    L_inv_Phi       = []; % clear in a parfor safe way
                    Phi_alpha       = [];
                    grad_L_w_matrix = grad_L_w_matrix * L_w;
                    grad_L_w_matrix = obj.fromGPU(grad_L_w_matrix);
                    
                    % accumulate gradient in matrix form
                    grad_L_w_sum    = grad_L_w_sum + grad_L_w_matrix;

                    %% report
                    obj.print_verbose('   t=%d, gradient took %0.2fs (%.3f GB available)\n', t, toc(timer), dev.AvailableMemory/1e9);
                    w = getCurrentWorker();
                    fprintf('   t=%d took %0.3fs on worker %d/%s\n', t, toc(timer0), spmdIndex, w.Host);
                end

                %% accumulate over workers
                nll         = spmdPlus(nll, 1);
                N_data      = spmdPlus(N_data, 1);
                grad_L_w_sum= spmdPlus(grad_L_w_sum, 1);
                grad_noise  = spmdPlus(grad_noise, 1);
            end

            %% collect result from parallel workers
            nll             = nll{1};
            N_data          = N_data{1};
            grad_L_w_sum    = grad_L_w_sum{1};
            grad_noise      = grad_noise{1};

            %% Finalize and correct sign of gradient if requested
            % Extract the lower triangular elements from the gradient matrix
            grad_nll_L_elements = obj.cholToVector(grad_L_w_sum);
            grad_nll = [grad_nll_L_elements; grad_noise];
            % Fix sign: L-BFGS-B minimizes, so the objective function should
            % return the true gradient of the NLL. If the gradient was derived
            % for maximizing log-likelihood, then multiply by -1.
            % Based on typical GP derivations, (alpha*alpha' - C_v_inv) is the correct
            % term for dNLL/dtheta. If your previous numerical check indicated
            % a flipped sign, this explicit multiplication is the fix.
            grad_nll = -grad_nll; 

            %% gather results inside spmd block
            %{
            if spmdSize > 1
                if spmdIndex == 1
                    % gather results from workers with tag 2
                    for worker = 2 : spmdSize
                        res     = spmdReceive(worker, 2);
                        nll     = nll + res{1};
                        grad_nll= grad_nll + res{2};
                        N_data  = N_data + res{3};
                    end
                else
                    % send results back to master with tag 2
                    spmdSend({nll, grad_nll, N_data}, 1, 2);
                end
                % ensure synchronisation across workers
                spmdBarrier;
            end
            %}

            %% Normalise by the number of data points
            nll = nll / N_data;
            grad_nll = grad_nll / N_data;
            fprintf('   trainingObjective on worker %d took %0.2fs\n', spmdIndex, toc(t_train))
        end

        function L_w_matrix = vectorToChol(obj, L_w_vec)
            % vectorToChol Converts a vector of lower triangular elements to a lower triangular matrix (Cholesky factor) L_w.
            % Inputs:
            %   L_w_vec: (vector) elements of the lower triangular matrix L_w.
            % Outputs:
            %   L_w_matrix: (MD x MD) lower triangular matrix.

            M       = size(obj.centers, 2);
            MD      = M * obj.D_out;

            L_w_matrix = zeros(MD, MD);
            
            % Get linear indices of the lower triangular part
            lower_tri_indices = tril(true(MD));
            
            % Map the vector elements to the matrix using these indices
            L_w_matrix(lower_tri_indices) = L_w_vec;
        end

        function L_w_vec = cholToVector(obj, L_w_matrix)
            % cholToVector Converts a lower triangular matrix (Cholesky factor) L_w to a vector of its elements.
            % Inputs:
            %   L_w_matrix: (MD x MD) lower triangular matrix.
            % Outputs:
            %   L_w_vec: (vector) elements of the lower triangular matrix L_w.

            M       = size(obj.centers, 2);
            MD      = M * obj.D_out;

            % Get linear indices of the lower triangular part
            lower_tri_indices = tril(true(MD));
            
            % Extract the elements into a vector
            L_w_vec = L_w_matrix(lower_tri_indices);
        end

        function print_verbose(obj, varargin)
            if obj.verbose
                fprintf(varargin{:});
            end
        end

        function x = toGPU(obj, x)
            if obj.useGPU
                x = gpuArray(single(x));
            end
        end
        function x = fromGPU(obj, x)
            if obj.useGPU
                x = double(gather(x));
            end
        end
    end
end
