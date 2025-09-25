function [nll, grad_nll] = trainingObjective(obj, hyperparams_vec)
    % [nll, grad_nll] = trainingObjective(obj, hyperparams_vec)
    %
    % trainingObjective Evaluates the negative log likelihood 
    % of the training data, given the hyperparameters encoded in hyperparams_vec 
    %
    % This function is called by the optimizer.
    % The gradient returned is d(NLL)/d(hyperparams).
    %
    % Input:
    %   obj             IncompressibleGP object
    %   hyperparams_vec (1,n_hyper) hyperparameters, encoded as [L_w_elements; log(noiseVariance)]
    % Output:
    %  nll              (scalar) negative log likelihood of the training data
    %  grad_nll         (1,n_hyper) gradient of the negative log likelihood with respect to the hyperparameters

    %% initialise
    t_train             = tic;
    M                   = size(obj.centers, 2);
    MD                  = M * obj.D_out;
    T                   = length(obj.dataX);

    % get cholesky factor from model
    L_w                 = obj.vectorToChol(hyperparams_vec(1:end-1));
    % get noise from model vector
    logNoiseVariance    = hyperparams_vec(end);
    noiseVariance       = exp(logNoiseVariance);
    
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
            gpuIndex    = mod(labindex, gpuDeviceCount()) + 1;
            dev         = gpuDevice(gpuIndex);
            reset(dev);
            obj.print_verbose('%.3f GB available on %d\n', dev.AvailableMemory/1e9, dev.Index);
            L_w         = obj.toGPU(L_w);
            obj.print_verbose('%.3f GB available on %d after allocating L_w\n', dev.AvailableMemory/1e9, dev.Index);
        end

        %% local loop accumulates 
        for t = labindex : numlabs : T % if not parallel, this is t=1:1:T
            %% find design matrix
            timer   = tic;
            timer0  = tic;
            X_t     = obj.dataX{t};
            V_t     = obj.reynolds(X_t, obj.dataV{t}); % subtract mean flow
            N_t     = size(X_t,2);
            y       = obj.toGPU(V_t(:)); % Column vector (3*N_t x 1)
            N_y     = length(y);

            % Compute Phi_t on-the-fly
            Phi_t   = []; % clear existing GPU memory
            Phi_t   = obj.designMatrix(X_t); % (N_vec_t x MD)
            Phi_t   = obj.toGPU(Phi_t);
            obj.print_verbose('   t=%d, designMatrix took %0.2fs (%.3f GB available)\n', t, toc(timer), dev.AvailableMemory/1e9);
            
            %% evaluate Kernel and solve its cholesky decomposition
            timer   = tic;
            %K_yy = Phi_t * Sigma_w * Phi_t' + noiseVariance * speye(N_y);
            K_yy    = Phi_t * L_w;
            Phi_t   = obj.fromGPU(Phi_t); % we need this later, but have to save gpu memory
            K_yy    = K_yy * K_yy';
            ondiag  = find(eye(N_y));
            K_yy(ondiag) = K_yy(ondiag) + noiseVariance;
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

            % Gradient w.r.t. logNoiseVariance
            % dC_v/d(logNoiseVariance) = noiseVariance * I
            %K_yy_inv    = L_K' \ inv(L_K);%L_K' \ (L_K \ eye(N_y));
            %temp_matrix = (alpha * alpha' - K_yy_inv);
            %trace_term  = trace(temp_matrix);
            trace_aa        = norm(alpha, 'fro')^2;
            trace_Kinv      = norm(inv(L_K), 'fro')^2;% inv(MD x MD) costs O(MD^3)
            trace_term      = trace_aa - trace_Kinv;
            trace_term      = obj.fromGPU(trace_term);
            grad_noise      = grad_noise + 0.5 * trace_term * noiseVariance;

            % Gradient w.r.t. L_w elements (vectorized)
            % dNLL/dL_w (matrix form) = Phi_t' * temp_matrix * Phi_t * L_w
            %grad_L_w_matrix = Phi_t' * temp_matrix * Phi_L_w;
            % = Phi_t' * alpha * alpha' * Phi_t * L_w
            % - Phi_t' * inv(L_K')*inv(L_K) * Phi_t * L_w
            Phi_t           = obj.toGPU(Phi_t);
            Phi_alpha       = Phi_t' * alpha;
            alpha           = []; % clear in a parfor safe way
            L_inv_Phi       = L_K \ Phi_t;% (MDxMD) \ (MDxN_vec_y), costs MD^2*N_vec_y
            Phi_t           = []; % clear in a parfor safe way
            L_K             = []; % clear L_K in a parfor safe way
            grad_L_w_matrix = (Phi_alpha *Phi_alpha' - L_inv_Phi'*L_inv_Phi);% costs O(MD^2*N_vec_y)
            L_inv_Phi       = []; % clear in a parfor safe way
            Phi_alpha       = [];
            grad_L_w_matrix = grad_L_w_matrix * L_w;% costs O(MD^3)
            grad_L_w_matrix = obj.fromGPU(grad_L_w_matrix);
            
            % accumulate gradient in matrix form
            grad_L_w_sum    = grad_L_w_sum + grad_L_w_matrix;

            %% report
            obj.print_verbose('   t=%d, gradient took %0.2fs (%.3f GB available)\n', t, toc(timer), dev.AvailableMemory/1e9);
            w = getCurrentWorker();
            fprintf('   t=%d took %0.3fs on worker %d/%s\n', t, toc(timer0), labindex, w.Host);
        end

        %% accumulate over workers
        nll         = gplus(nll, 1);
        N_data      = gplus(N_data, 1);
        grad_L_w_sum= gplus(grad_L_w_sum, 1);
        grad_noise  = gplus(grad_noise, 1);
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

    %% Normalise by the number of data points
    nll = nll / N_data;
    grad_nll = grad_nll / N_data;
    fprintf('   trainingObjective on worker %d took %0.2fs\n', labindex, toc(t_train))
end