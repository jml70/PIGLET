classdef TwoPointTwoTimeCorrelation < TwoPointCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % TwoPointTwoTimeCorrelation base class
    % 
    % defines the interface for constructing a two point, two-time
    % correlation
    properties
        tau         (1,:)   double = [];% timesteps at which two-time velocity correlation is sampled
        lags        (1,:)   double = [];% time lags at which two-time correlation is evaluated
        n_tau       (1,1)   double = 0;
    end

    %% constructor
    methods
        function obj = TwoPointTwoTimeCorrelation(tau)
            % default arguments
            arguments
                tau         (1,:)   double = 1 % time lags
            end

            % base class constructor
            n_tau       = length(tau);
            obj         = obj@TwoPointCorrelation(3, n_tau);
            obj.tau     = tau;
            obj.n_tau   = n_tau;

            % number of isotropic correlation / covariance functions
            % for two-time correlation at uniform time lags tau = 1 : M
            % there are 2M-1 possible time separations
            % there are longitudinal/transverse correlations for each pair
            M           = n_tau;
            lag_ij      = obj.tau - obj.tau';
            tau_i       = ones(M,1) * obj.tau;
            tau_j       = tau_i';
            [obj.lags,ind,pairmap] = unique(lag_ij);
            obj.pairmap = reshape(pairmap, [M M]);
            obj.pairs   = [tau_i(ind), tau_j(ind)];
            obj.n_covar = length(obj.lags); % ==2M-1?
        end

        %% apply stationarity constraint
        function makeStationary(obj)
            arguments
                obj     (1,1)   TwoPointTwoTimeCorrelation
            end
            error('not implemented in base class');
        end

        %% covariance tensor
        function R_mnpq = covarianceTensor(obj, xp, xq, m, n)
            % covarianceTensor(xp, xq, m, n)
            % 
            % Evaluate the two-point covariance R(xp, xq) for
            % all pairs of data points xp and xq
            %
            % Input:
            %   xp      (3,P)   3D spatial coordinates of P points at tau(m)
            %   xq      (3,Q)   3D spatial coordinates of Q points at tau(n)
            %   m       (1,1)   time lag for first set of feature points
            %   n       (1,1)   time lag for second set of feature points
            % Output:
            %   R       (3,P,3,Q) covariance between velocity tensors
            arguments
                obj     (1,1) IsotropicTwoPointTwoTimeCorrelation
                xp      (3,:) double
                xq      (3,:) double
                m       (1,1) double {mustBePositive,mustBeInteger} = 1
                n       (1,1) double {mustBePositive,mustBeInteger} = 1
            end
            P           = size(xp, 2);
            Q           = size(xq, 2);
            assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
            error('not implemented in base class');
        end

        %% covariance inner product
        function R_ip = covarianceInnerProduct(obj, xm, xn, un, mrange, nrange, options)
            % covarianceInnerProduct(xp, xq, uq)
            %
            % Evaluate the inner product of the covariance tensor R(xp,xq) 
            % with the feature tensor uq
            % Input:
            %   xm      (1,M)   cell array, each entry contains:
            %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
            %   xn      (1,N)   cell array, each entry contains:
            %       [3,Q(n)] double: spatial coordinates of Q(n) points
            %   un      (1,N)   cell array, each entry contains
            %       [3,Q(n)] double: velocity sampled at each of Q(m) points
            %   m       (1,M)   timestep tau(m) to evaluate
            %   n       (1,N)   timestep tau(n) to evaluate
            % Output:
            %   RQ      (3,P) inner product between R_m(xp,xq) and uq
            arguments
                obj     (1,1)   TwoPointTwoTimeCorrelation
                xm      (1,:)   cell
                xn      (1,:)   cell
                un      (1,:)   cell
                mrange  (1,1)   double {mustBePositive,mustBeInteger} = find(obj.tau == 0)
                nrange  (1,:)   double {mustBePositive,mustBeInteger} = 1 : obj.featureDimension
                options.Gradient    (1,3)   double {mustBeNonnegative,mustBeInteger} = [0 0 0] % gradient operator to apply d/dx_p
                options.Property    (1,:)   = 'UU'
            end
            M   = length(mrange);
            N   = length(nrange);

            % xp_t must be right size
            assert(size(xm,2) == M, 'xm must be a cell vector [1,%d]', M);
            assert(size(xn,2) == N, 'xn must be a cell vector [1,%d]', N);
            assert(size(un,2) == N, 'un must be a cell vector [1,%d]', N);
            % check elements of xp_t are matrices
            assert(all(cellfun(@(x)ismatrix(x),xm)), 'xm must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),xn)), 'xn must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),un)), 'un must be a cell array of 3 x Q(n) matrices');
            % check matrices are 3 x ? ...
            assert(all(cellfun(@(x)size(x,1)==3,xm)), 'xm must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,xn)), 'xn must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,un)), 'un must be a cell array of 3 x P(m) matrices');
            % check second dimension of matrices match
            P       = cellfun(@(x) size(x,2), xm);
            Q       = cellfun(@(x) size(x,2), xn);
            Qu      = cellfun(@(x) size(x,2), un);
            for i = 1 : N
                assert(Qu(i) == Q(i), 'size(un{%d}) must match size(xn{%d})', i, i);
            end

            %% iterate over particles p
            assert(M == 1, 'not implemented for M>1'); % 
            R_ip       = zeros([3 P]);
            for in = 1 : N
                parfor q = 1 : Q(in)
                    R_mn        = obj.covarianceTensor(xm{1}, xn{in}(:,q), mrange, nrange(in), ...
                        'Derivative', [options.Gradient 0 0 0], ...
                        'Property', options.Property);
                    R_mn_dot_un = sum(R_mn .* shiftdim(un{in}(:,q), -2), [3 4]);
                    R_ip        = R_ip + R_mn_dot_un;
                end
            end
        end

        %% kriging reconstruction
        function out = interpolate(obj, query, pos, vel, acc, m, n, options)
            % interpolate data (xm,um,tau(m)) at query points (xn,tau(n))
            % using Kriging regression, 
            % retaining up to n_modes_max degrees of freedom
            %
            % Input:
            %   query       (3,Q)   spatial coordinates of Q query points
            %   pos         (1,M)   cell array, each entry contains:
            %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
            %   vel         (1,M)   cell array, each entry contains:
            %       [3,P(m)] double: velocity sampled at each of P(m) points
            %   acc         (1,M)   cell array, each entry contains
            %       [3,P(m)] double: acceleration sampled at each of P(m) points
            %   m           (1,M)   timesteps tau(m) of data points
            %   n           (1,1)   timestep  tau(n) of query points
            % Optional named parameters
            %   n_sigma     (1,1)   sigma-threshold at which to clip POD coefficients
            %   Uncertainty (1,1)   flag to compute uncertainy
            %   VGT         (1,1)   flag to compute velocity gradient directly
            % Output:
            %   a structure containing the following fields
            %   velocity    (3,Q)   Kriging interpolation of feature data at Q query points
            %   uncertainty (3,Q)   uncertainty in reconstruction, if requested
            %   vgt         (3,3,Q) velocity gradient tensor, if requested
            %   vel_noise   (1,M)   cell array with estimate of noise on each measured velocity input
            %   vel_noise_var (1,1) mean square noise estimate in velocity input
            arguments
                obj         (1,1)   TwoPointTwoTimeCorrelation
                query       (3,:)   double
                pos         (1,:)   cell
                vel         (1,:)   cell
                acc         (1,:)   cell
                m           (1,:)   {mustBeInteger,mustBePositive}
                n           (1,1)   {mustBeInteger,mustBePositive}
                options.n_sigma     (1,1) = 4;     % limit on number of standard deviations away from mean
                options.Uncertainty (1,1) = false; % compute uncertainty
                options.VGT         (1,1) = false; % compute velocity gradient tensor
            end
            n_sigma             = options.n_sigma;
            M                   = length(m);
            P                   = cellfun(@(x) size(x,2), pos);
            Q                   = size(query,2);
            % particle cloud data must be right size
            assert(size(pos,2) == M, 'pos must be a cell vector [1,%d]', M);
            assert(size(vel,2) == M, 'vel must be a cell vector [1,%d]', M);
            cokriging           = ~isempty(acc);
            if cokriging
                assert(size(acc,2) == M, 'acc must be a cell vector [1,%d]', M);
            end            
            % check elements of xp_t are matrices
            assert(all(cellfun(@(x)ismatrix(x),pos)), 'pos must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),vel)), 'vel must be a cell array of 3 x P(m) matrices');
            if cokriging
                assert(all(cellfun(@(x)ismatrix(x),acc)), 'acc must be a cell array of 3 x P(m) matrices');
            end
            % check matrices are 3 x ? ...
            assert(all(cellfun(@(x)size(x,1)==3,pos)), 'xm must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,vel)), 'um must be a cell array of 3 x P(m) matrices');
            if cokriging
                assert(all(cellfun(@(x)size(x,1)==3,acc)), 'um must be a cell array of 3 x P(m) matrices');
            end
            
            %% initialise output structure
            out                = struct();
            out.position       = query;
            out.velocity       = nan(size(query));
            out.uncertainty    = nan(size(query));
            out.vgt            = nan(3,3,size(query,2));
            out.vel_noise      = []; % estimated noise in input
            out.vel_noise_var  = 0;  % variance of error in input

            %% evaluate two-point correlation of feature data
            fprintf('   evaluating event covariance\n');
            tic;
            EE                  = cell(M, M);
            event               = [];
            event_var           = [];
            if cokriging
                %% event covariance in co-kriging case
                for i = 1 : M
                    %% evaluate velocity/acceleration fluctuation relative to mean
                    [uprime,~,aprime]= obj.reynolds(pos{i}, vel{i}, acc{i});
                    [uvar,avar]     = obj.reynoldsStress(pos{i});
                    % evaluate normal Reynolds stress from one-point data
                    % this includes the noise contribution
                    uvar            = cat(2, uvar(:,1,1), uvar(:,2,2), uvar(:,3,3))';
                    avar            = cat(2, avar(:,1,1), avar(:,2,2), avar(:,3,3))';
                
                    %% save in event vector
                    ua_prime        = [uprime; aprime];
                    ua_var          = [uvar; avar];
                    event           = [event; ua_prime(:)]; %#ok<AGROW> 
                    event_var       = [event_var; ua_var(:)]; %#ok<AGROW> 
                
                    %% evaluate covariance tensor
                    for j = i : M
                        % construct block correlation matrix for event
                        % E_i = [u1(x1) u2(x1) u3(x1) a1(x1) a2(x1) a3(x1) ...]'
                        % EiEj_uu is 3 x P(i) x 3 x P(j)
                        EiEj_uu     = obj.covarianceTensor(pos{i}, pos{j}, m(i), m(j), 'Property', 'UU');
                        EiEj_aa     = obj.covarianceTensor(pos{i}, pos{j}, m(i), m(j), 'Property', 'AA');
                        EiEj_au     = obj.covarianceTensor(pos{i}, pos{j}, m(i), m(j), 'Property', 'AU');
                        EiEj        = cell(2, 1, 2);
                        EiEj{1,1,1} = EiEj_uu;
                        EiEj{2,1,2} = EiEj_aa;
                        EiEj{2,1,1} = EiEj_au;
                        EiEj{1,1,2} = permute(EiEj_au, [3 4 1 2]);
                        EiEj        = cell2mat(EiEj);
                        % EiEj is now 6 x P(i) x 6 x P(j)
                        EiEj        = reshape(EiEj, [6*P(i) 6*P(j)]);
                        EE{i,j}     = EiEj;
                        EE{j,i}     = EiEj.';
                    end
                end 
            else
                %% event covariance in ordinary kriging case
                for i = 1 : M
                    %% evaluate velocity fluctuation relative to mean
                    uprime          = obj.reynolds(pos{i}, vel{i});
                    uvar            = obj.reynoldsStress(pos{i});
                    % evaluate normal Reynolds stress from one-point data
                    % this includes the noise contribution
                    uvar            = cat(2, uvar(:,1,1), uvar(:,2,2), uvar(:,3,3))';

                    %% save in event vector
                    event           = [event; uprime(:)]; %#ok<AGROW> 
                    event_var       = [event_var; uvar(:)]; %#ok<AGROW> 
                    %% evaluate covariance tensor
                    for j = i : M
                        EiEj        = obj.covarianceTensor(pos{i}, pos{j}, m(i), m(j));
                        EiEj        = reshape(EiEj, [3*P(i) 3*P(j)]);
                        EE{i,j}     = EiEj;
                        EE{j,i}     = EiEj.';
                    end
                end
            end

            %% convert from cell array
            EE                  = cell2mat(EE);
            eventsize           = numel(event);
            EE                  = reshape(EE, [eventsize eventsize]);
            event_var           = max(0, event_var);% ensure positive

            %% add noise contribution on diagonal
            % replace diagonal with noise contribution
            %EE_diag             = diag(EE);
            %noise_var           = event_var - EE_diag;
            %mean_noise_var      = mean(abs(noise_var));% ensure noise variance is non-negative
            mean_noise_var      = obj.noiseVariance;
            
            % add spatially uniform noise contribution to diagonal
            EE_noise            = speye(eventsize) * mean_noise_var;
            EE_total_energy     = trace(EE);% represents energy of underlying signal
            EE                  = EE + EE_noise;
            EE_noisy_energy     = trace(EE);% represents energy of noisy signal

            %% normalise event
            % normalisation is required when we mix velocity/acceleration
            % signals
            % event_white = inv(EE) * event
            %             = diag(scale) * diag(1/scale) * inv(EE) * diag(1/scale) * diag(scale) * event
            normalise=cokriging;
            if normalise
                scale           = 1 ./ sqrt(event_var(:));
                EE              = EE .* scale .* scale';
                event           = event .* scale;
            end
            
            %% report
            fprintf('      |EE - EE''| = %g\n', norm(EE-EE.','fro'));
            fprintf('      |EE| = %g\n', norm(EE, 'fro'));
            fprintf('      took %0.1f s\n', toc);

            %% ensure positive definite condition
            fprintf('   solving for eigenvalues...\n');% ensure symmetric correlation matrix
            tic;
            % find eigenvalues, sorted in descending magnitude
            EE              = 1/2 * (EE + EE.');
            trEE            = trace(EE);
            [U,EE_eigs]     = eig(EE);
            [EE_eigs,order] = sort(real(diag(EE_eigs)), 'descend');
            U               = U(:,order);

            fprintf('      max eig:   %f\n', max(EE_eigs));
            fprintf('      min eig:   %f\n', min(EE_eigs));
            fprintf('      avg noise: %g\n', mean_noise_var);
            fprintf('      %6d / %6d eigs > 0\n', nnz(EE_eigs>0), numel(EE_eigs));
            fprintf('      %6d / %6d eigs > %g\n', nnz(EE_eigs>mean_noise_var), numel(EE_eigs), mean_noise_var);
            fprintf('      took %0.1f s\n', toc);

            %% evaluate whitened event
            tic;    
            % truncate modes
            energy_frac     = 0.9999;% aim to recover 99.99% of signal energy
            n_modes         = find(cumsum(EE_eigs)>trEE*energy_frac, 1, 'first');
            if isempty(n_modes)
                n_modes     = eventsize;
            end
            EE_total_energy     = sum(EE_eigs);% represents energy of underlying signal
            EE_truncated_energy = sum(EE_eigs(1:n_modes));% represents energy contained in truncated signal
            EE_norm             = sum(EE_eigs.^2);% frobenius norm of EE
            EE_error_norm       = sum(EE_eigs(n_modes+1:end).^2);% frobenius norm of residual
            fprintf('   reconstructing, %d/%d modes\n', n_modes, eventsize);
            fprintf('      |EE| = %g\n', sum(EE_eigs.^2));
            fprintf('      |EE - EE+| = %g = %5.2f%%\n', EE_error_norm, EE_error_norm/EE_norm*100);
            fprintf('      tr(EE ) = %g\n', EE_total_energy);
            fprintf('      tr(EE+) = %g\n', EE_truncated_energy);
            fprintf('      %0.2f%% of energy captured\n', EE_truncated_energy/EE_total_energy*100);
            fprintf('      solving for whitened event\n');
            
            Sigma_vec       = EE_eigs(1:n_modes);
            U               = U(:,1:n_modes);
            Sigma           = diag(sparse(Sigma_vec));
            assert(all(Sigma_vec>0), 'event variance must be positive');
            % evaluate whitened event by projecting onto POD mode and
            % normalising by standard deviation
            event_white     = sqrt(Sigma) \ (U' * event(:));
            % avoid numerical errors by limiting extreme events
            fprintf('      POD coefficient rms = %g\n', rms(event_white));
            fprintf('      POD coefficient max = %g\n', max(abs(event_white)));
            event_white     = max(-n_sigma, min(n_sigma, event_white));
            n_clipped       = nnz(event_white == -n_sigma | event_white == n_sigma);
            fprintf('      clipped %d coefficients at %0.1f sigma, %0.2f%% below threshold\n', ...
                n_clipped, n_sigma, (1-n_clipped/n_modes)*100);
            % solve EE*event_white = event
            event_white     = U  * (sqrt(Sigma) \ event_white);
            fprintf('   projection took %0.1f s\n', toc);

            if normalise
                event_white = event_white .* scale;
            end

            %% evaluate measurement noise
            qqfprintf('   evaluating measument noise...\n');
            % this evaluates inner product between covariance of data
            % (without noise model) and whitened event. ideally, we should have
            %   EE*event_white = event
            % but the presence of noise and clipping means this is not so
            event_interp    = (EE-EE_noise) * event_white;
            event_noise     = event - event_interp;
            event_energy    = mean(event.^2);
            event_noise_energy=mean(event_noise.^2);
            event_SNR       = event_energy/event_noise_energy;
            % reorder to cell array corresponding to input
            out.vel_noise   = mat2cell(reshape(event_noise, 3, []), 3, P);
            out.vel_noise_var= event_noise_energy;
            fprintf('   mean square signal: %g\n', event_energy);
            fprintf('   mean square noise:  %g\n', event_noise_energy);
            fprintf('   model noise:        %g\n', obj.noiseVariance);
            fprintf('   estimated SNR:      %.1f dB\n', 10*log10(event_SNR));

            %% add mean flow field
            fprintf('   reconstructing mean flow ... ');
            tic;
            [~,uq_bar]     = obj.reynolds(query, zeros(size(query)));
            fprintf('took %0.1f s\n', toc);

            %% reconstruct features at query points xq from whitened event
            fprintf('   reconstructing turbulent fluctuation ... ');
            tic;
            if ~cokriging
                % evaluate in ordinary Kriging case
                event_white     = reshape(event_white, 3, []);
                um_white        = mat2cell(event_white, 3, P);
                uquery          = obj.covarianceInnerProduct({query}, pos, um_white, n, m);
                uquery          = reshape(uquery, [3 Q]);
            else
                % evaluate on co-kriging case
                event_white     = reshape(event_white, 3, 2, []);
                u_white         = mat2cell(squeeze(event_white(:,1,:)), 3, P);
                a_white         = mat2cell(squeeze(event_white(:,2,:)), 3, P);
                % contribution from velocity-velocity correlation
                uquery_vel      = obj.covarianceInnerProduct({query}, pos, u_white, n, m);
                % contribution from velocity-acceleration correlation
                uquery_acc      = obj.covarianceInnerProduct({query}, pos, a_white, n, m, 'Property', 'UA');
                % for some reason, flipping sign here gives "correct" output
                uquery          = reshape(uquery_vel - uquery_acc, [3 Q]);
            end
            % add mean flow
            uquery              = uquery + uq_bar;
            fprintf('took %0.1f s\n', toc);
            out.velocity        = uquery;

            %% optionally evaluate uncertainty
            if ~options.Uncertainty
                return;
            end
            if cokriging
                error('uncertainty not implemented for cokriging');
            end
            assert(M == 1 && m == n, 'uncertainty only implemented for M=N=1');
            fprintf('   evaluating kriging uncertainty... ');
            tic;
            chunksize       = ceil(4e5/P);% requires some tuning for cache optimisation
            qstart          = 1 : chunksize : Q;
            qend            = min(Q, qstart+chunksize-1);
            nchunk          = length(qstart);
            u_var_ary       = cell(1, nchunk);
            parfor chunk = 1 : length(qstart)
                % see Cressie & Johannesson 2008 Fixed Rank Kriging for
                % very large spatial datasets, equation 2.10
                qq          = qstart(chunk) : qend(chunk);
                % covariance tensor for this data point, (3,P,3,numel(qq))
                C           = obj.covarianceTensor(pos{1}, query(:,qq), m, n); % Rij(x_p, x_q) at t=0
                % solve for the Kriging standard error 
                C           = reshape(C, [3*P, 3*numel(qq)]);
                UtC         = U' * C; % (n_modes, 3*numel(qq))
                k_dot_C     = sum(UtC.^2 ./ Sigma_vec(:), 1);
                k_dot_C     = reshape(k_dot_C, 3, []);
                % evaluate autocorrelation
                %u_var_max   = obj.reynoldsStress(query(:,qq));
                %u_var_max   = [u_var_max(:,1,1), u_var_max(:,2,2), u_var_max(:,3,3)]';
                u_var_max   = zeros(3, length(qq));
                for i = 1 : length(qq)
                    Rij_qq  = squeeze(obj.covarianceTensor(query(:,qq(i)), query(:,qq(i)), m, m));
                    u_var_max(:,i) = diag(Rij_qq);
                end
                % apply uniform white noise model
                u_var_max   = u_var_max + mean_noise_var;
                u_var       = u_var_max - k_dot_C;
                u_var_ary{1,chunk} = u_var;
            end
            u_var           = cell2mat(u_var_ary);
            fprintf('took %0.1f s\n', toc);
            out.uncertainty = u_var;

            %% optionally reconstruct velocity gradient 
            if ~options.VGT
                return
            end
            error('not implemented');
            fprintf('   reconstructing velocity gradient... ');
            tic;
            vgt             = zeros([3 3 Q]);
            for c = 1 : 3
                grad        = [0 0 0];
                grad(c)     = 1;
                vgt(:,c,:)  = reshape(obj.covarianceInnerProduct({query}, pos, um_white, n, m, grad), [3 1 Q]);
            end
            fprintf('took %0.1f s\n', toc);
            out.vgt         = vgt;
        end
    end
end