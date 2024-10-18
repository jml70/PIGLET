classdef IsotropicTwoPointTwoTimeCorrelation < TwoPointTwoTimeCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % IsotropicTwoPointTwoTimeCorrelation
    % extends TwoPointTwoTimeCorrelation
    % 
    % a class to construct a two point, two time correlation
    % function from scattered data, for a homogeneous and isotropic flow
    %
    properties
        rvec        (1,:)   double = [];% radial coordinate (break points) at which correlation function is sampled
        n_r         (1,1)   double = 0; % number of break points
        alphaUU     (:,2,:) double = 0;% spline coefficients for basis functions for velocity-velocity correlation
        alphaAU     (:,2,:) double = 0;% spline coefficients for basis functions for velocity-acceleration correlation
        alphaAA     (:,2,:) double = 0;% spline coefficients for basis functions for acceleration-acceleration correlation
        BtB         (:,:,:) double = 0;% LHS of least squares fit
        BtUU        (:,2,:) double = 0;% RHS of least squares fit for velocity-velocity correlation
        BtAU        (:,2,:) double = 0;% RHS of least squares fit for velocity-acceleration correlation
        BtAA        (:,2,:) double = 0;% RHS of least squares fit for acceleration-acceleration correlation
        CtC         (:,:,:) double = 0;% LHS of least squares fit
        CtUU        (:,2,:) double = 0;% RHS of least squares fit for velocity-velocity correlation
        CtAU        (:,2,:) double = 0;% RHS of least squares fit for velocity-acceleration correlation
        CtAA        (:,2,:) double = 0;% RHS of least squares fit for acceleration-acceleration correlation
    end

    methods
        %% constructor
        function obj = IsotropicTwoPointTwoTimeCorrelation(rvec, tau)
            % default arguments
            arguments
                rvec        (1,:)   double {mustBeNonnegative}   
                tau         (1,:)   double = 1
            end

            % base class constructor
            obj         = obj@TwoPointTwoTimeCorrelation(tau);

            % specify radial coordinate system
            assert(rvec(1) == 0, 'first radial coordinate must be zero')
            obj.rvec    = rvec;
            obj.n_r     = length(rvec);
            % define knot vector for spline basis
            k           = obj.splineorder+1;
            obj.knots   = {augknt(rvec,k)};
            % number of spline basis functions
            obj.n_knots = length(obj.knots{1});
            obj.n_basis = length(obj.knots{1}) - k; 

            % pre allocate memory for coefficients
            obj.BtB     = zeros([obj.n_basis, obj.n_basis, obj.n_covar]);
            obj.BtUU    = zeros(obj.n_basis, 2, obj.n_covar);
            obj.BtAA    = zeros(obj.n_basis, 2, obj.n_covar);
            obj.BtAU    = zeros(obj.n_basis, 2, obj.n_covar);
            obj.CtC     = zeros([obj.n_basis, obj.n_basis, obj.n_covar]);
            obj.CtUU    = zeros(obj.n_basis, 2, obj.n_covar);
            obj.CtAA    = zeros(obj.n_basis, 2, obj.n_covar);
            obj.CtAU    = zeros(obj.n_basis, 2, obj.n_covar);
            obj.alphaUU = zeros(obj.n_basis, 2, obj.n_covar);
            obj.alphaAA = zeros(obj.n_basis, 2, obj.n_covar);
            obj.alphaAU = zeros(obj.n_basis, 2, obj.n_covar);
        end

        %% Reynolds stress
        function uiuj = reynoldsStress(obj, x)
            arguments
                obj         (1,1)   IsotropicTwoPointTwoTimeCorrelation
                x           (3,:)   double
            end
            %% find velocity variance
            u_var       = obj.covarianceTensor([0;0;0], [0;0;0], 1, 1);
            u_var       = squeeze(u_var);
            n_x         = size(x,2);
            uiuj        = repmat(shiftdim(u_var, -1), [n_x 1 1]);
            % uiuj is of size (n_points,3,3)
        end
        
        %% addTrainingData
        function addTrainingData(obj, pos, vel, acc, ind)
            % addTrainingData(xp, up, xq, uq)
            % adds training data to build a two point correlation function
            % 
            % correlation is built from all possible pairs of points 
            %   pos{m}(:,p)   and pos{n}(:,q) 
            % and their associated features
            %   vel{m}(:,p)   and vel{n}(:,q)
            %   acc{m}(:,p)   and acc{n}(:,q)
            % at times 
            %   obj.tau(m)     and obj.tau(n)
            % where
            %   p = 1..P(m)    and q=1..P(n)
            % 
            % Input:
            %   pos    (1,:)   cell
            %       3D spatial coordinates of P scattered data points
            %       contains (3,P(m)) double arrays of coordinates
            %   vel    (1,:)   cell
            %       3D velocity data sampled at each point p and lag m
            %           (obj.lags(m), xp_t{m}(:,p))
            %   acc    (1,:)   cell
            %       3D acceleration data sampled at each point q and lag n
            %           (obj.lags(n), xp_t{n}(:,j))
            arguments
                obj     (1,1)   IsotropicTwoPointTwoTimeCorrelation
                pos     (1,:)   cell
                vel     (1,:)   cell
                acc     (1,:)   cell
                ind     (1,:)   cell
            end
            M       = obj.featureDimension;
            
            % pos, vel and acc must be right size
            assert(size(pos,2) == obj.featureDimension, 'pos must be a cell vector [1,%d]', M);
            assert(size(vel,2) == obj.featureDimension, 'vel must be a cell vector [1,%d]', M);
            assert(size(acc,2) == obj.featureDimension, 'acc must be a cell vector [1,%d]', M);
            % check elements of xp_t are matrices
            assert(all(cellfun(@(x)ismatrix(x),pos)), 'pos must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),vel)), 'vel must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),acc)), 'acc must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)ismatrix(x),ind)), 'ind must be a cell array of 1 x P(m) vectors');
            % check matrices are 3 x ? ...
            assert(all(cellfun(@(x)size(x,1)==3,pos)), 'xp_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,vel)), 'up_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==3,acc)), 'xq_t must be a cell array of 3 x P(m) matrices');
            assert(all(cellfun(@(x)size(x,1)==1,ind)), 'xq_t must be a cell array of 3 x P(m) matrices');
            % check second dimension of matrices match
            P       = cellfun(@(x) size(x,2), pos);
            for m = 1 : M
                assert(isequal(size(pos{m}), size(vel{m})), 'size(vel{%d}) must match size(pos{%d})', m, m);
                assert(isequal(size(pos{m}), size(acc{m})), 'size(acc{%d}) must match size(pos{%d})', m, m);
                assert(isequal(size(pos{m},2), size(ind{m},2)), 'size(ind{%d},2) must match size(pos{%d},2)', m, m);
            end

            %% evaluate all two-time correlations from provided data
            done                = false(M,M);
            for m = 1 : M
                for n = 1 : M
                    %% avoid duplicating effort
                    if done(m,n)
                        continue;
                    end
                    
                    %% tensor indices
                    ip          = obj.pairmap(m,n);
                    xp          = pos{m};
                    xq          = pos{n};
                    up          = vel{m};
                    uq          = vel{n};
                    ap          = acc{m};
                    aq          = acc{n};
                    indp        = ind{m};
                    indq        = ind{n};
    
                    %% exhaustively index all particle pairs
                    [pp,qq]     = ndgrid(1:P(m), 1:P(n));
                    pp          = pp(:);
                    qq          = qq(:);
                    % for m ~= n, exclude the self contribution, since this
                    % biases statistics due to Lagrangian correlation
                    ok          = (indp(pp) ~= indq(qq)) | (m == n);
                    pp          = pp(ok,1);
                    qq          = qq(ok,1);
                    n_pairs     = numel(pp);

                    %% evaluate pairwise displacement
                    % unit vector of displacement
                    delta_pq    = xp(:,pp) - xq(:,qq);
                    r           = sqrt(sum(delta_pq.^2,1));
                    rhat        = delta_pq ./ r;
                    r0          = r == 0;
                    clear delta_pq;
                    % velocity and acceleration for each pair
                    up          = reshape(up(:, pp), [3 n_pairs]);
                    uq          = reshape(uq(:, qq), [3 n_pairs]);
                    ap          = reshape(ap(:, pp), [3 n_pairs]);
                    aq          = reshape(aq(:, qq), [3 n_pairs]);
    
                    %% evaluate spline basis functions
                    B0_r        = obj.splinebasis(r, 0);
                    B1_r        = obj.splinebasis(r, 1);
                    % generic spline basis
                    B0_r        = sparse(B0_r); % ensure sparse
                    % basis for incompressible representation of transverse correlation
                    C0_r        = B0_r + 1/2*r(:).*B1_r;

                    %% projection onto longitudinal and transverse autocorrelation function
                    % we evaluate the two-point correlation tensor
                    % Rij(x, x') = 1/2 <a_i(x)b_j(x') + a_i(x')b_j(x)>
                    % where
                    %   x <=> x_p  and x' <=> x_q
                    %   a = a(x_p), a' = a(x_q)
                    %   b = b(x_p), b' = b(x_q)
                    % 
                    up_dot_r        = dot(up, rhat, 1);
                    uq_dot_r        = dot(uq, rhat, 1);
                    ap_dot_r        = dot(ap, rhat, 1);
                    aq_dot_r        = dot(aq, rhat, 1);
                    % velocity-velocity correlation
                    Ruu_ii          = dot(up, uq, 1);
                    Ruu_LL          = up_dot_r .* uq_dot_r;
                    Ruu_LL(r0)      = Ruu_ii(r0)/3; % isotropic relation
                    Ruu_NN          = 1/2*(Ruu_ii - Ruu_LL);
                    % acceleration-acceleration correlation
                    Raa_ii          = dot(ap, aq, 1);
                    Raa_LL          = ap_dot_r .* uq_dot_r;
                    Raa_LL(r0)      = Raa_ii(r0)/3; % isotropic relation
                    Raa_NN          = 1/2*(Raa_ii - Raa_LL);
                    % velocity-acceleration correlation
                    Rau_ii          = 1/2*(dot(up, aq, 1) + dot(ap, uq, 1));
                    Rau_LL          = 1/2*(up_dot_r.*aq_dot_r + ap_dot_r.*uq_dot_r);
                    Rau_LL(r0)      = Rau_ii(r0)/3; % isotropic relation
                    Rau_NN          = 1/2*(Rau_ii - Rau_LL);
                    
                    %% accumulate
                    B_dot_B         = B0_r.' * B0_r;
                    C_dot_C         = C0_r.' * C0_r;
                    B_dot_Ruu_LL    = B0_r.' * Ruu_LL(:);
                    B_dot_Ruu_NN    = B0_r.' * Ruu_NN(:);
                    B_dot_Raa_LL    = B0_r.' * Raa_LL(:);
                    B_dot_Raa_NN    = B0_r.' * Raa_NN(:);
                    B_dot_Rau_LL    = B0_r.' * Rau_LL(:);
                    B_dot_Rau_NN    = B0_r.' * Rau_NN(:);
                    C_dot_Ruu_LL    = C0_r.' * Ruu_LL(:);
                    C_dot_Ruu_NN    = C0_r.' * Ruu_NN(:);
                    C_dot_Raa_LL    = C0_r.' * Raa_LL(:);
                    C_dot_Raa_NN    = C0_r.' * Raa_NN(:);
                    C_dot_Rau_LL    = C0_r.' * Rau_LL(:);
                    C_dot_Rau_NN    = C0_r.' * Rau_NN(:);

                    obj.BtB(:,:,ip) = obj.BtB(:,:,ip)   + B_dot_B;
                    obj.CtC(:,:,ip) = obj.CtC(:,:,ip)   + C_dot_C;
                    % velocity-velocity 
                    obj.BtUU(:,1,ip)= obj.BtUU(:,1,ip)  + B_dot_Ruu_LL;
                    obj.BtUU(:,2,ip)= obj.BtUU(:,2,ip)  + B_dot_Ruu_NN;
                    obj.CtUU(:,1,ip)= obj.CtUU(:,1,ip)  + C_dot_Ruu_LL;
                    obj.CtUU(:,2,ip)= obj.CtUU(:,2,ip)  + C_dot_Ruu_NN;
                    % acceleration-acceleration
                    obj.BtAA(:,1,ip)= obj.BtAA(:,1,ip)  + B_dot_Raa_LL;
                    obj.BtAA(:,2,ip)= obj.BtAA(:,2,ip)  + B_dot_Raa_NN;
                    obj.CtAA(:,1,ip)= obj.CtAA(:,1,ip)  + C_dot_Raa_LL;
                    obj.CtAA(:,2,ip)= obj.CtAA(:,2,ip)  + C_dot_Raa_NN;
                    % velocity-acceleration
                    obj.BtAU(:,1,ip)= obj.BtAU(:,1,ip)  + B_dot_Rau_LL;
                    obj.BtAU(:,2,ip)= obj.BtAU(:,2,ip)  + B_dot_Rau_NN;
                    obj.CtAU(:,1,ip)= obj.CtAU(:,1,ip)  + C_dot_Rau_LL;
                    obj.CtAU(:,2,ip)= obj.CtAU(:,2,ip)  + C_dot_Rau_NN;
                    
                    %% avoid duplicating effort
                    % avoid duplicating effort for
                    %       xp = pos(m) and xq = pos(n)
                    % with  xp = pos(n) and xq = pos(m)
                    ip1                 = obj.pairmap(n,m);
                    obj.BtB(:,:,ip1)    = obj.BtB(:,:,ip1)  + B_dot_B;
                    obj.BtUU(:,1,ip1)   = obj.BtUU(:,1,ip1) + B_dot_Ruu_LL;
                    obj.BtUU(:,2,ip1)   = obj.BtUU(:,2,ip1) + B_dot_Ruu_NN;
                    obj.BtAA(:,1,ip1)   = obj.BtAA(:,1,ip1) + B_dot_Raa_LL;
                    obj.BtAA(:,2,ip1)   = obj.BtAA(:,2,ip1) + B_dot_Raa_NN;
                    obj.CtC(:,:,ip1)    = obj.CtC(:,:,ip1)  + C_dot_C;
                    obj.CtUU(:,1,ip1)   = obj.CtUU(:,1,ip1) + C_dot_Ruu_LL;
                    obj.CtUU(:,2,ip1)   = obj.CtUU(:,2,ip1) + C_dot_Ruu_NN;
                    obj.CtAA(:,1,ip1)   = obj.CtAA(:,1,ip1) + C_dot_Raa_LL;
                    obj.CtAA(:,2,ip1)   = obj.CtAA(:,2,ip1) + C_dot_Raa_NN;
                    % note anti-symmetry of velocity-acceleration
                    % correlation in time
                    obj.CtAU(:,1,ip1)   = obj.CtAU(:,1,ip1) - B_dot_Rau_LL;
                    obj.CtAU(:,2,ip1)   = obj.CtAU(:,2,ip1) - B_dot_Rau_NN;
                    done(n,m)           = true;
                end
            end
        end

        %% accumulate training data
        function accumulate(obj, correlation)
            % accumulate(correlation)
            % 
            % accumulate data from another two-point correlation model
            % is equivalent to performing addTrainingData with the data
            % used to train the correlation model <correlation>
            %
            % Input:
            %   correlation     (1,1)   IsotropicTwoPointCorrelation
            arguments
                obj         (1,1) IsotropicTwoPointTwoTimeCorrelation
                correlation (1,1) IsotropicTwoPointTwoTimeCorrelation
            end
            assert(isequal(obj.splineorder, correlation.splineorder), 'order of spline must match');
            assert(isequal(obj.rvec, correlation.rvec), 'radial coordinate must match');
            assert(isequal(obj.knots, correlation.knots), 'knot points must match');
            assert(isequal(obj.n_covar, correlation.n_covar), 'number of features/correlation functions must match');

            obj.CtC         = obj.CtC   + correlation.CtC;
            obj.CtUU        = obj.CtUU  + correlation.CtUU;
            obj.CtAA        = obj.CtAA  + correlation.CtAA;
            obj.CtAU        = obj.CtAU  + correlation.CtAU;

            obj.BtB         = obj.BtB   + correlation.BtB;
            obj.BtUU        = obj.BtUU  + correlation.BtUU;
            obj.BtAA        = obj.BtAA  + correlation.BtAA;
            obj.BtAU        = obj.BtAU  + correlation.BtAU;
        end

        %% apply stationarity constraint
        function makeStationary(obj)
            % apply statistical stationarity constraint 
            % <u(t) u(t+tau)> = <u(t-tau) u(t)>
            for ip0 = 1 : obj.n_covar
                % time lag of this correlation pair
                lag     = obj.lags(ip0);
                % find index of corresponding time lag -tau
                ip1     = find(obj.lags == -lag, 1);
                % apply symmetry
                if all(all(obj.CtC(:,:,ip0) == 0))
                    % no data present, duplicate
                    obj.CtC(:,:,ip0) = obj.CtC(:,:,ip1);
                    obj.CtUU(:,:,ip0) = obj.CtUU(:,:,ip1);
                    obj.CtAA(:,:,ip0) = obj.CtAA(:,:,ip1);
                    obj.CtAU(:,:,ip0) =-obj.CtAU(:,:,ip1);% antisymmetry in time
                else
                    % data present for both, average together
                    CtC_avg = mean(obj.CtC(:,:,[ip0 ip1]), 3);
                    CtUU_avg = mean(obj.CtUU(:,:,[ip0 ip1]), 3);
                    CtAA_avg = mean(obj.CtAA(:,:,[ip0 ip1]), 3);
                    CtAU_avg = 1/2*(obj.CtAU(:,:,ip0) - obj.CtAU(:,:,ip1));
                    obj.CtC(:,:,ip0) = CtC_avg;
                    obj.CtC(:,:,ip1) = CtC_avg;
                    obj.CtUU(:,:,ip0) = CtUU_avg;
                    obj.CtUU(:,:,ip1) = CtUU_avg;
                    obj.CtAA(:,:,ip0) = CtAA_avg;
                    obj.CtAA(:,:,ip1) = CtAA_avg;
                    obj.CtAU(:,:,ip0) = CtAU_avg;
                    obj.CtAU(:,:,ip1) = CtAU_avg;
                end
            end
        end

        %% assign correlation function from reference data
        function assign(obj, RLL, RNN, m, n)
            % assign(RLL, RNN, m, n)
            % 
            % assign two-point correlation function to specified data
            % Input:
            %   RLL         (1,n_r) longitudinal correlation function
            %   RNN         (1,n_r) transverse correlation function
            %   m           (1,1)   index of first timestep
            %   n           (1,1)   index of second timestep
            arguments
                obj     (1,1)       IsotropicTwoPointTwoTimeCorrelation
                RLL     (1,:)       double
                RNN     (1,:)       double
                m       (1,1)       double {mustBePositive,mustBeInteger}
                n       (1,1)       double {mustBePositive,mustBeInteger}
            end
            assert(length(RLL) == obj.n_r, 'longitudinal correlation function RLL must be (1,%d)', obj.n_r);
            assert(length(RNN) == obj.n_r, 'transverse correlation function RNN must be (1,%d)', obj.n_r);
            assert(m <= obj.featureDimension, 'index m=%d must be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'index m=%d must be in interval [1,%d]', n, obj.featureDimension);

            %% get index of correlation function
            ip          = obj.pairmap(m,n);

            %% evaluate spline coefficients
            B0_r        = obj.splinebasis(obj.rvec, 0);
            B1_r0       = obj.splinebasis(0, 1);
            B3_r0       = obj.splinebasis(0, 3);
            % solve for spline coefficients, subject to gradient condition
            % RLL' = RNN' = 0 at r = 0
            % RLL''' = RNN''' = 0 at r = 0            
            BtB         = B0_r.' * B0_r;
            Bt_RLL      = B0_r.' * RLL(:);
            Bt_RNN      = B0_r.' * RNN(:);
            alpha_LL    = lsqlin(BtB, Bt_RLL, [], [], [B1_r0;B3_r0], [0;0]);
            alpha_NN    = lsqlin(BtB, Bt_RNN, [], [], [B1_r0;B3_r0], [0;0]);
            obj.CtC(:,:,ip) = BtB;
            obj.CtUU(:,1,ip) = Bt_RLL;
            obj.CtUU(:,2,ip) = Bt_RNN;
            obj.alphaUU(:,1,ip)=alpha_LL;
            obj.alphaUU(:,2,ip)=alpha_NN;
        end

        %% fit correlation function to training data
        function fit(obj, lambda, solenoidal, xperiodic)
            % fit(solenoidal)
            %
            % fit correlation function to training data
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            %   solenoidal  (1,1)   logical
            %       flag indicating whether solenoidal relationships
            %       between longitudinal/transverse correlations should be
            %       enforced
            %   xperiodic   (1,:)   optional argument for enforcing
            %   positive definite fourier transform
            arguments
                obj         (1,1)   IsotropicTwoPointTwoTimeCorrelation
                lambda      (1,1)   double {mustBeNonnegative} = 0
                solenoidal  (1,1)   logical = false
                xperiodic   (1,:)   double = []
            end

            if isempty(xperiodic)
                xperiodic   = obj.rvec;
            end

            obj.alphaUU = zeros(obj.n_basis, 2, obj.n_covar);
            % solve for autocorrelation pairs first
            % then solve for cross-correlation, since this uses
            % autocorrelation data
            [~,ip_order]= sort(obj.pairs(:,1) == obj.pairs(:,2),'descend');

            for c = ip_order(:)'
                %% set up linear system
                % simultaneously solve the system of equations
                % CtC * alpha_LL = Ct_RLL
                % CtC * alpha_NN = Ct_RNN
                % subject to linear constraints 

                % evaluate spline basis
                B0_r        = obj.splinebasis(obj.rvec, 0);
                B1_r        = obj.splinebasis(obj.rvec, 1);
                B2_r        = obj.splinebasis(obj.rvec, 2);

                [m,n,~]     = find(obj.pairmap == c, 1);
                Ct_RLL      = obj.CtUU(:, 1, c);
                Ct_RNN      = obj.CtUU(:, 2, c);
                % find smallest eigenvalue of normal matrix
                lambdaC     = eig(obj.CtC(:,:,c));
                % apply ridge regression with factor chosen to limit
                % condition number to rcond_max
                rcond_max   = 1e12;
                alpha       = max(lambdaC) / rcond_max;
                Gamma       = speye(size(obj.CtC,1)) * alpha;
                
                % evaluate smoothing spline regularisation
                %{
                integrand   = diff(B2_r, 1, 1);
                Gamma       = zeros(obj.n_basis, obj.n_basis);
                for i = 1 : obj.n_basis
                    for j = 1 : obj.n_basis
                        Gamma(i,j) = sum(integrand(:,i).*integrand(:,j));
                    end
                end
                Gamma       = lambda * squeeze(Gamma);
                %}

                % we solve the coefficients for longitudinal and transverse
                % functions simultaneously
                %   Sigma * alpha = y
                % alpha_LL = alpha(1:obj.n_basis,1)
                % alpha_NN = alpha(obj.n_basis+1:end,1)
                Sigma       = obj.CtC(:,:,c) + Gamma;
                Sigma       = blkdiag(Sigma,Sigma); %#ok<AGROW> 
                y           = [Ct_RLL; Ct_RNN];

                %% define linear constraint on gradient at r = 0
                % gradient constraint at r = 0, and r=r_max
                % dRLL/dr = 0,
                % dRNN/dr = 0,
                A_grad      = [obj.splinebasis(0, 1)];
                A_grad      = blkdiag(A_grad, A_grad); %#ok<AGROW> 
                b_grad      = [0; 0];

                %% define positive definite correlation constraint
                % cosine transform of autocorrelation function must have
                % positive coefficients. cross-correlation functions must
                % be bounded 

                % define operator R_x = A_Rx * alpha
                % for a set of points 
                %   x = obj.rvec(1:end, end-1:-1:2)
                %A_Rx        = B0_r([1:obj.n_r, obj.n_r-1:-1:2], :);
                A_Rx        = obj.splinebasis(xperiodic, 0);
                A_Rx        = A_Rx([1:end,end-1:-1:2], :);
                % convolution matrix for fourier transform
                % extract only real (cosine) component, since
                %   fft(x([1:end, end-1:-1:1]) is real
                n_x         = size(A_Rx,1); % n_x always even
                A_PSD       = real(dftmtx(n_x)) * A_Rx;

                if m == n
                    % autocorrelation function must have positive definite
                    % spectrum which is monotonic decreasing
                    %   E(k) = fft(R(x)) >= 0
                    % and E(k1) <= E(k2) for k1 > k2
                    %
                    % construct linear constraint A*alpha <= b
                    % DA_PSD*alpha = E(k+1) - E(k) <= 0
                    %  A_PSD*alpha = E(k) >= 0
                    % difference between fourier coefficients
                    DA_PSD      = A_PSD(2:n_x/2+1,:) - A_PSD(1:n_x/2,:);
                    % define linear constraint A*alpha <= b
                    A           = [-A_PSD, 0*A_PSD; 0*A_PSD, -A_PSD; DA_PSD, 0*DA_PSD];
                    b           = zeros(size(A,1),1);
                else
                    % cross-correlation function spectrum is bounded by
                    % autocorrelation spectrum
                    %   |E_12(k)| <= sqrt(E_11(k) E_22(k))
                    ip_mm       = obj.pairmap(m,m);
                    ip_nn       = obj.pairmap(n,n);
                    PSD_RmmLL   = A_PSD*obj.alphaUU(:,1,ip_mm);
                    PSD_RmmNN   = A_PSD*obj.alphaUU(:,2,ip_mm);
                    PSD_RnnLL   = A_PSD*obj.alphaUU(:,1,ip_nn);
                    PSD_RnnNN   = A_PSD*obj.alphaUU(:,2,ip_nn);
                    % obtain upper bound for copectrum
                    CS_LL_ub    = sqrt(max(0, PSD_RmmLL .* PSD_RnnLL));
                    CS_NN_ub    = sqrt(max(0, PSD_RmmNN .* PSD_RnnNN));
                    % write linear constraint A*alpha <= b for cospectrum
                    A           = [A_PSD, 0*A_PSD; -A_PSD, 0*A_PSD; 0*A_PSD, A_PSD; 0*A_PSD, -A_PSD];
                    b           = [CS_LL_ub; CS_LL_ub; CS_NN_ub; CS_NN_ub];
                end

                %% define solenoidal constraint
                % RLL + 1/2 * r * dRLL/dr - RNN = 0
                A_solenoidal= zeros(0, obj.n_basis*2);
                b_solenoidal= [];
                if solenoidal
                    A_solenoidal = [B0_r + 0.5 * obj.rvec(:) .* B1_r, -B0_r];
                    b_solenoidal = zeros(obj.n_r, 1);
                    % disapply constraint at last data point
                    %A_solenoidal = A_solenoidal(1:end-1,:);
                    %b_solenoidal = b_solenoidal(1:end-1,:);
                end

                %% combine constraints
                A_eq        = [A_grad; A_solenoidal];
                b_eq        = [b_grad; b_solenoidal];

                %% solve system subject to equality constraint
                options     = optimoptions('lsqlin',...
                    'MaxIterations', 1e6, ... 
                    'Algorithm', 'active-set', ...
                    'Display', 'final');
                % solve without constraint
                alpha0      = Sigma \ y;
                % solve with linear equality constraint only
                %alpha1      = lsqlin(Sigma, y, [], [], A_eq, b_eq, [], [], alpha0, options);
                % solve with all constraints
                alpha_LLNN  = lsqlin(Sigma, y, A, b, A_eq, b_eq, [], [], alpha0, options);
                alpha_LL    = alpha_LLNN(1:obj.n_basis, 1);
                alpha_NN    = alpha_LLNN(obj.n_basis+1:end, 1);
                % store 
                obj.alphaUU(:,1,c) = alpha_LL;
                obj.alphaUU(:,2,c) = alpha_NN;
            end
        end

        %% correlation function spline
        function [RLL, RNN] = spline(obj, m, n)
            % [RLL, RNN] = spline(m, n)
            %
            % Evaluate spline for feature tensor at index m,n
            arguments
                obj     (1,1)   IsotropicTwoPointTwoTimeCorrelation
                m       (1,1)   {mustBePositive,mustBeInteger}
                n       (1,1)   {mustBePositive,mustBeInteger}
            end
            ip      = obj.correlationIndex(m, n);
            alpha_LL= obj.alphaUU(:, 1, ip);
            alpha_NN= obj.alphaUU(:, 2, ip);
            RLL     = spmak(obj.knots{1}, alpha_LL(:));
            RNN     = spmak(obj.knots{1}, alpha_NN(:));
        end

        %% correlation
        function [RLL, RNN] = correlation(obj, ri, derivative, m, n, property)
            % [RLL, RNN] = correlation(r, derivative)
            %
            % Evaluate the longitudinal and transverse correlation 
            % functions at scalar separation r
            %
            % Optionally, if derivative is specified, evaluate instead the
            % derivative d^p/dr^p RLL(r) and d^p/dr^p RLL(r)
            % at order p = derivative
            % 
            % Input:
            %   r           (1,n_r)   scalar distance between points
            %   derivative  (1,1)     order of derivative to take (=0)
            %   m           (1,1)     index of first  feature to correlate
            %   n           (1,1)     index of second feature to correlate
            % Output:
            %   RLL         (n_r,obj.n_covar) longitudinal velocity correlation function
            %   RNN         (n_r,obj.n_covar) transverse   velocity correlation function
            arguments
                obj         (1,1)   IsotropicTwoPointTwoTimeCorrelation
                ri          (1,:)   double {mustBeNonnegative} = []
                derivative  (1,1)   double {mustBeNonnegative,mustBeInteger} = 0
                m           (1,:)   double {mustBePositive,mustBeInteger} = [];
                n           (1,:)   double {mustBePositive,mustBeInteger} = [];
                property    (1,:)   = 'UU';
            end
            assert(derivative <= obj.splineorder, 'derivative must be less than order of spline (=%d)', obj.splineorder);

            %% size of input
            n_ri    = numel(ri);
            
            if isempty(m) || isempty(n)
                ipairs  = 1 : obj.n_covar;
            else
                ipairs  = obj.correlationIndex(m, n);
            end
            npairs  = length(ipairs);
            RLL     = zeros(n_ri,npairs);
            RNN     = zeros(n_ri,npairs);

            %% evaluate spline basis functions
            % at required derivative order
            Bn_r    = obj.splinebasis(ri, derivative);

            %% evaluate spline fit
            for n = 1 : npairs
                ip = ipairs(n);
                if strcmpi(property, 'UU')
                    RLL(:,n) = Bn_r * obj.alphaUU(:,1,ip);
                    RNN(:,n) = Bn_r * obj.alphaUU(:,2,ip);
                elseif strcmpi(property, 'AA')
                    RLL(:,n) = Bn_r * obj.alphaAA(:,1,ip);
                    RNN(:,n) = Bn_r * obj.alphaAA(:,2,ip);
                elseif strcmpi(property, 'AU') || strcmpi(property, 'UA')
                    RLL(:,n) = Bn_r * obj.alphaAU(:,1,ip);
                    RNN(:,n) = Bn_r * obj.alphaAU(:,2,ip);
                else
                    error('unrecognised correlation function %s', property);
                end
            end
        end

        %% covariance tensor
        function R_mnpq = covarianceTensor(obj, xp, xq, m, n, deriv)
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
                deriv   (1,6) double {mustBeNonnegative,mustBeInteger} = [0 0 0 0 0 0]
            end
            P           = size(xp, 2);
            Q           = size(xq, 2);
            assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
            
            %% exhaustively index all particle pairs
            [pp,qq]     = ndgrid(1:P, 1:Q);
            pp          = pp(:);
            qq          = qq(:);
            n_pairs     = numel(pp);

            %% evaluate pairwise displacement
            % unit vector of displacement
            delta_pq    = xp(:,pp) - xq(:,qq);
            r           = sqrt(sum(delta_pq.^2,1));
            rhat        = delta_pq ./ r;
            clear delta_pq;
            rirj        = reshape(rhat, [3 1 P Q]) .* reshape(rhat, [1 3 P Q]);
            r0          = r == 0;
            rirj(:,:,r0)= repmat(eye(3)/3, [1 1 nnz(r0)]);

            %% evaluate correlation
            derivorder  = sum(deriv);
            switch derivorder
            case 0
                [RLL, RNN]  = obj.correlation(r, 0, m, n);
                RLL         = reshape(RLL, [1 1 P Q]);
                RNN         = reshape(RNN, [1 1 P Q]);
                R_mnpq      = rirj .* (RLL-RNN) + eye(3) .* RNN;
                % reorder to (3,P,3,Q) covariance between data tensors
                R_mnpq      = permute(R_mnpq, [1 3 2 4]);
            case 1
                % get direction of unit vector r projected in gradient direction e_k
                e_k         = deriv(1:3) - deriv(4:6);% see definition of delta_pq
                rkek        = sum(e_k(:) .* rhat, 1);
                eirj        = e_k(:) .* reshape(rhat, [1 3 P Q]);
                riej        = permute(eirj, [2 1 3 4]);
                % correlation function and its derivatives
                [RLL, RNN]  = obj.correlation(r, 0, m, n);
                [dRLL,dRNN] = obj.correlation(r, 1, m, n);
                % reshape
                RLL         = reshape(RLL(:)./r(:), [1 1 P Q]);% note divide by r here
                RNN         = reshape(RNN(:)./r(:), [1 1 P Q]);
                dRLL        = reshape(dRLL, [1 1 P Q]);
                dRNN        = reshape(dRNN, [1 1 P Q]);
                rkek        = reshape(rkek, [1 1 P Q]);
                % evaluate correlation
                R_mnpq      = eye(3).*dRNN.*rkek ...
                            + (dRLL-dRNN - 2*(RLL-RNN)).*rirj.*rkek ...
                            + (RLL-RNN).*(eirj + riej);
                % correlation must vanish at r=0
                R_mnpq(:,:,r==0)=0;
                % reorder to (3,P,3,Q) covariance between data tensors
                R_mnpq      = permute(R_mnpq, [1 3 2 4]);
            otherwise
                error('spatial derivative of order %d or higher not implemented', derivorder);
            end
        end
        
        %% reduce feature dimension
        function ret = reduceFeatures(obj, featureIndex)
            % reduceFeatures(featureIndex)
            % 
            % return a duplicate IsotropicTwoPointTwoTimeCorrelation object
            % with features in the feature tensor specified by featureIndex
            %
            % i.e. 3 x M feature tensor is feature_{ij}
            % is reduced to 3 x M' where
            %   j = featureIndex
            %   M'= length(featureIndex)
            arguments
                obj             (1,1)   IsotropicTwoPointTwoTimeCorrelation
                featureIndex    (1,:)   double {mustBePositive,mustBeInteger} = 1
            end
            assert(all(featureIndex >= 1 & featureIndex <= obj.featureDimension), 'feature index outside of range [1,%d]', obj.featureDimension);
            tauprime        = obj.tau(featureIndex);
            ret             = IsotropicTwoPointTwoTimeCorrelation(obj.rvec, tauprime);
            [~,mapping]     = ismember(ret.lags, obj.lags);
            % map data
            ret.CtC         = obj.CtC(:, :, mapping);
            ret.CtU         = obj.CtUU(:, :, mapping);
            ret.alpha       = obj.alphaUU(:, :, mapping);
            assert(ret.n_covar == size(ret.alpha,3), 'wuh woh shaggy womefing went wong')
        end
    end
end