classdef IsotropicTwoPointTwoTimeCorrelation < TwoPointTwoTimeCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % IsotropicTwoPointTwoTimeCorrelation
    % extends TwoPointTwoTimeCorrelation
    % 
    % a class to construct a two point, two time correlation
    % function from scattered data, for a homogeneous and isotropic flow
    %
    properties
        kappa       (1,:)   double = [];% wavenumber coordinate for basis functions
        n_kappa     (1,:)   double = 0; % number of wavenumber coordinates
        rvec        (1,:)   double = [];% radial coordinate (break points) at which correlation function is sampled
        n_r         (1,1)   double = 0; % number of break points
        u_var       (1,1)   double = 0; % estimate of velocity variance
        a_var       (1,1)   double = 0; % estimate of acceleration variance
        au_var      (1,1)   double = 0; % estimate of velocity-acceleration covariance
        u_var_sum   (1,1)   double = 0; % accumulator for velocity variance
        a_var_sum   (1,1)   double = 0; % accumulator for acceleration variance
        au_var_sum  (1,1)   double = 0; % accumulator for velocity-acceleration covariance


        n_var_sum   (1,1)   double = 0; % 
        lambda      (1,:)   double = 0; % regularisation parameter
        alphaUU     (:,2,:) double = 0;% spline coefficients for basis functions for velocity-velocity correlation
        alphaAU     (:,3,:) double = 0;% spline coefficients for basis functions for velocity-acceleration correlation
        alphaAA     (:,2,:) double = 0;% spline coefficients for basis functions for acceleration-acceleration correlation
        BtB         (:,:,:) double = 0;% LHS of least squares fit
        BtUU        (:,2,:) double = 0;% RHS of least squares fit for velocity-velocity correlation
        BtAU        (:,3,:) double = 0;% RHS of least squares fit for velocity-acceleration correlation
        BtAA        (:,2,:) double = 0;% RHS of least squares fit for acceleration-acceleration correlation
        BtUUU       (:,:)   double = 0;% RHS of least squares fit for third order velocity correlation
        BtAUU       (:,:)   double = 0;% RHS of least squares fit for third order velocity-acceleration correlation
        BtUUUU      (:,:)   double = 0;% RHS of least squares fit for fourth order velocity correlation
        CtC         (:,:,:) double = 0;% LHS of least squares fit
        CtUU        (:,2,:) double = 0;% RHS of least squares fit for velocity-velocity correlation
        CtAU        (:,3,:) double = 0;% RHS of least squares fit for velocity-acceleration correlation
        CtAA        (:,2,:) double = 0;% RHS of least squares fit for acceleration-acceleration correlation
        DtD         (:,:,:) double = 0;% LHS of fit for velocity-acceleration correlation
        DtAU        (:,:)   double = 0;% RHS of fit for velocity-acceleration correlation
    end

    methods
        %% constructor
        function obj = IsotropicTwoPointTwoTimeCorrelation(rvec, tau, kappa)
            % default arguments
            arguments
                rvec        (1,:)   double {mustBeNonnegative}   
                tau         (1,:)   double = 1
                kappa       (1,:)   double = []
            end

            % base class constructor
            obj         = obj@TwoPointTwoTimeCorrelation(tau);

            % specify radial coordinate system for bins 
            assert(rvec(1) == 0, 'first radial coordinate must be zero')
            obj.rvec    = rvec;
            obj.n_r     = length(rvec);
            % define knot vector for spline basis
            k           = obj.splineorder+1;
            obj.knots   = {augknt(rvec,k)};
            % number of spline basis functions
            obj.n_knots = length(obj.knots{1});
            obj.n_basis = length(obj.knots{1}) - k; 

            % define wavenumber coordinate
            if isempty(kappa)
                dr      = mean(diff(rvec));
                kappa   = (0 : obj.n_r) / obj.n_r * pi/dr;
            end
            obj.kappa   = kappa;
            obj.n_kappa = length(kappa);

            % pre allocate memory for coefficients
            obj.BtB     = zeros([obj.n_kappa, obj.n_kappa, obj.n_covar]);
            obj.BtUU    = zeros(obj.n_kappa, 2, obj.n_covar);
            obj.BtAA    = zeros(obj.n_kappa, 2, obj.n_covar);
            obj.BtAU    = zeros(obj.n_kappa, 3, obj.n_covar);
            obj.BtUUU   = zeros(obj.n_kappa, obj.n_covar);
            obj.BtAUU   = zeros(obj.n_kappa, obj.n_covar);
            obj.BtUUUU  = zeros(obj.n_kappa, obj.n_covar);
            obj.CtC     = zeros([obj.n_kappa, obj.n_kappa, obj.n_covar]);
            obj.CtUU    = zeros(obj.n_kappa, 2, obj.n_covar);
            obj.CtAA    = zeros(obj.n_kappa, 2, obj.n_covar);
            obj.CtAU    = zeros(obj.n_kappa, 3, obj.n_covar);
            obj.DtD     = zeros([obj.n_kappa, obj.n_kappa, obj.n_covar]);
            obj.DtAU    = zeros(obj.n_kappa, obj.n_covar);

            obj.alphaUU = zeros(obj.n_basis, 2, obj.n_covar);
            obj.alphaAA = zeros(obj.n_basis, 2, obj.n_covar);
            obj.alphaAU = zeros(obj.n_basis, 3, obj.n_covar);
        end

        %% sinc basis
        function basis = sincbasis(obj, r, deriv)
            arguments
                obj     (1,1) IsotropicTwoPointTwoTimeCorrelation
                r       (1,:)
                deriv   (1,1)
            end
            switch(deriv)
            case 0
                % MATLAB sinc(x) = sin(pi*x)/(pi*x)
                basis = sinc(obj.kappa .* r(:) / pi);
            case 1
                kr    = obj.kappa .* r(:);
                basis = (cos(kr) - sinc(kr/pi))./r(:);
                basis(r==0,:)=0;% avoid NaN at origin
            case 2
                kr    = obj.kappa .* r(:);
                basis = (-2*cos(kr) + (2-kr.^2).*sinc(kr/pi)) ./ r(:).^2;
                basis(r==0,:)=-obj.kappa.^2/3;% avoid NaN at origin
            case 3
                kr    = obj.kappa .* r(:);
                basis = obj.kappa.^3.*(-kr.*(-6+kr.^2).*cos(kr) + 3*(-2+kr.^2).*sin(kr))./kr.^4; 
                basis(r==0,:)=0;
                basis(:,obj.kappa==0)=0;
            otherwise
                error('derivative %d not implemented', deriv);
            end
        end

        %% sine basis
        function basis = sinebasis(obj, r, deriv)
            arguments
                obj     (1,1) IsotropicTwoPointTwoTimeCorrelation
                r       (1,:)
                deriv   (1,1)
            end
            % f(k,r) = sin(k*r/2)^2/(k*r/2)
            % q(k,r) = -(2*sin(k*r) + k^2*r^2*sin(k*r) - 2*k*r*cos(k*r))/(2*k*r^2)

            kr    = obj.kappa .* r(:);
            kr2   = kr / 2;

            switch(deriv)
            case 0
                % MATLAB sinc(x) = sin(pi*x)/(pi*x)
                basis = sin(kr2) .* sinc(kr2 / pi);
                %basis = 1/2 * sin(kr2) .* sinc(kr2 / pi) + 1/2*sin(kr);
                %basis = -(2*sin(kr) + kr.^2.*sin(kr) - 2*kr.*cos(kr)).*obj.kappa./(2*kr.^2);
                %basis(r==0,:) = 0;
            case 1
                sinckr= sinc(kr2/pi);
                basis = obj.kappa .* sinckr .* (cos(kr2) - 1/2*sinckr);
                %basis  = 1/2*obj.kappa .* sinckr .* (cos(kr2) - 1/2*sinckr) ...
                %       + 1/2*obj.kappa .* cos(kr);
            case 2
                basis = -(2*cos(kr).*(1 - kr.^2) +2*kr.*sin(kr) - 2)./(kr.^3).*obj.kappa.^2;
                basis(r==0,:)=0;
                basis(:,obj.kappa==0)=0;
            otherwise
                error('derivative %d not implemented', deriv);
            end
        end

        %% cosine basis 
        function basis = cosinebasis(obj, r, deriv)
            arguments
                obj     (1,1) IsotropicTwoPointTwoTimeCorrelation
                r       (1,:)
                deriv   (1,1)
            end
            switch(deriv)
            case 0
                basis = cos(obj.kappa .* r(:));
            case 1
                basis =-sin(obj.kappa .* r(:)) .* obj.kappa;
            case 2
                basis =+cos(obj.kappa .* r(:)) .* obj.kappa.^2;
            case 3
                basis =-sin(obj.kappa .* r(:)) .* obj.kappa.^3;
            otherwise
                error('derivative %d not implemented', deriv);
            end
        end

        %% Reynolds stress
        function [uiuj, aiaj] = reynoldsStress(obj, x)
            arguments
                obj         (1,1)   IsotropicTwoPointTwoTimeCorrelation
                x           (3,:)   double
            end
            %% find velocity variance
            n_x         = size(x,2);
            uiuj        = repmat(shiftdim(eye(3)*obj.u_var,-1), [n_x 1 1]);
            if nargout > 1
                aiaj    = repmat(shiftdim(eye(3)*obj.a_var,-1), [n_x 1 1]);
            end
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

            %% add to variance estimate
            for m = 1 : M
                % exclude NaN data
                ok            = all(isfinite(vel{m}), 1) & all(isfinite(acc{m}), 1);
                obj.u_var_sum = obj.u_var_sum + sum(vel{m}(:, ok).^2, 'all')/3;
                obj.a_var_sum = obj.a_var_sum + sum(acc{m}(:, ok).^2, 'all')/3;
                obj.au_var_sum= obj.au_var_sum+ sum(vel{m}(:, ok).*acc{m}(:, ok), 'all')/3;
                obj.n_var_sum = obj.n_var_sum + nnz(ok);
            end

            %% evaluate all two-time correlations from provided data
            done                = false(M,M);
            for m = 1 : M
                for n = 1 : M
                    %% avoid duplicating effort
                    if done(m,n)
                        continue;
                    end
                    ip              = obj.pairmap(m,n);

                    %% accumulate in chunks to control memory usage
                    maxpairs        = 5e3;
                    prange          = 1 : P(m);
                    chunksize       = ceil(maxpairs/P(n));
                    n_chunks        = ceil(P(m) / chunksize);
                    chunksize       = chunksize*ones(1,n_chunks);
                    chunksize(end)  = P(m) - sum(chunksize(1:end-1));
                    prange          = mat2cell(prange, 1, chunksize);
                    B_dot_B         = 0;
                    B_dot_Ruu_LL    = 0;
                    B_dot_Ruu_NN    = 0;
                    B_dot_Raa_LL    = 0;
                    B_dot_Raa_NN    = 0;
                    B_dot_Rau_LL    = 0;
                    B_dot_Rau_NN    = 0;
                    B_dot_Ruuu      = 0;
                    B_dot_Rauu      = 0;
                    B_dot_Ruuuu     = 0;
                    %
                    C_dot_C         = 0;
                    C_dot_Ruu_LL    = 0;
                    C_dot_Ruu_NN    = 0;
                    C_dot_Raa_LL    = 0;
                    C_dot_Raa_NN    = 0;
                    C_dot_Rau_LL    = 0;
                    C_dot_Rau_NN    = 0;
                    % odd functions
                    D_dot_D         = 0;
                    D_dot_Rau_SS    = 0;

                    parfor chunk = 1 : n_chunks
                        %% exhaustively index all particle pairs
                        [pp,qq]     = ndgrid(prange{chunk}, 1:P(n));
                        pp          = pp(:);
                        qq          = qq(:);
                        % exclude the self contribution, since this
                        % biases statistics due to Lagrangian correlation
                        % and measurement noise
                        ok          = (ind{m}(pp) ~= ind{n}(qq));% | (m==n);
                        % exclude NaN and Inf data
                        okpp        = all(isfinite(pos{m}(:,pp)),1) & all(isfinite(vel{m}(:,pp)),1) & all(isfinite(acc{m}(:,pp)), 1);
                        okqq        = all(isfinite(pos{n}(:,qq)),1) & all(isfinite(vel{n}(:,qq)),1) & all(isfinite(acc{n}(:,qq)), 1);
                        ok          = ok & okpp & okqq;
                        % select only valid pairs
                        pp          = pp(ok,1);
                        qq          = qq(ok,1);
                        n_pairs     = numel(pp);

                        %% evaluate pairwise displacement
                        % unit vector of displacement
                        delta_pq    = pos{n}(:,qq) - pos{m}(:,pp);
                        r           = sqrt(sum(delta_pq.^2,1));
                        rhat        = delta_pq ./ r;
                        r0          = r == 0;
                        % velocity and acceleration for each pair
                        up          = reshape(vel{m}(:, pp), [3 n_pairs]);
                        uq          = reshape(vel{n}(:, qq), [3 n_pairs]);
                        ap          = reshape(acc{m}(:, pp), [3 n_pairs]);
                        aq          = reshape(acc{n}(:, qq), [3 n_pairs]);

                        %% evaluate sinc basis functions
                        B0_r        = obj.sincbasis(r, 0);
                        %B1_r        = obj.sincbasis(r, 1);
                        %C0_r        = B0_r + 1/2*r(:).*B1_r;
                        C0_r        = 1/2*(B0_r + obj.cosinebasis(r,0));
                        D0_r        = obj.sinebasis(r, 0);
    
                        %% projection onto and transverse correlation function
                        % we evaluate the two-point correlation function
                        % Rij(x, x') = <a_i b_j>
                        % where
                        %   x <=> x_p  and x' <=> x_q
                        %   a = a(x_p), a' = a(x_q)
                        %   b = b(x_p), b' = b(x_q)
                        
                        % project onto longitudinal component
                        up_dot_r        = dot(rhat, up, 1);
                        uq_dot_r        = dot(rhat, uq, 1);
                        ap_dot_r        = dot(rhat, ap, 1);
                        aq_dot_r        = dot(rhat, aq, 1);
                        
                        % velocity-velocity correlation
                        Ruu_ii          = dot(up, uq, 1);
                        Ruu_LL          = up_dot_r .* uq_dot_r;
                        Ruu_LL(r0)      = Ruu_ii(r0)/3; % isotropy condition
                        Ruu_NN          = 1/2*(Ruu_ii - Ruu_LL);
                        % acceleration-acceleration correlation
                        Raa_ii          = dot(ap, aq, 1);
                        Raa_LL          = ap_dot_r .* aq_dot_r;
                        Raa_LL(r0)      = Raa_ii(r0)/3; % isotropy condition
                        Raa_NN          = 1/2*(Raa_ii - Raa_LL);
                        % velocity-acceleration correlation
                        Rau_ii          = 1/2*(dot(up, aq, 1) + dot(ap, uq, 1));
                        Rau_LL          = 1/2*(up_dot_r .* aq_dot_r + uq_dot_r .* ap_dot_r);
                        Rau_LL(r0)      = Rau_ii(r0)/3; % isotropy condition
                        Rau_NN          = 1/2*(Rau_ii - Rau_LL);
                        Rau_SS          = dot(rhat, cross(ap, uq, 1), 1);%this will flip sign if rhat points other way
                        Rau_SS(r0)      = 0;% vanishes at origin
                        % third order velocity correlation
                        Ruuu            = up_dot_r .* uq_dot_r.^2;
                        Ruuu(r0)        = 0;
                        % third order velocity acceleration correlation
                        Rauu            = ap_dot_r .* uq_dot_r.^2;
                        Rauu(r0)        = 0;
                        % fourth order velocity correlation
                        Ruuuu           = up_dot_r.^2 .* uq_dot_r.^2;
                        Ruuuu(r0)       = 0;
                        
                        %% accumulate in temporary buffer
                        B_dot_B         = B_dot_B      + (B0_r.' * B0_r);
                        B_dot_Ruu_LL    = B_dot_Ruu_LL + (B0_r.' * Ruu_LL(:));
                        B_dot_Ruu_NN    = B_dot_Ruu_NN + (B0_r.' * Ruu_NN(:));
                        B_dot_Raa_LL    = B_dot_Raa_LL + (B0_r.' * Raa_LL(:));
                        B_dot_Raa_NN    = B_dot_Raa_NN + (B0_r.' * Raa_NN(:));
                        B_dot_Rau_LL    = B_dot_Rau_LL + (B0_r.' * Rau_LL(:));
                        B_dot_Rau_NN    = B_dot_Rau_NN + (B0_r.' * Rau_NN(:));
                        % higher order correlations
                        B_dot_Ruuu      = B_dot_Ruuu   + (B0_r.' * Ruuu(:));
                        B_dot_Rauu      = B_dot_Rauu   + (B0_r.' * Rauu(:));
                        B_dot_Ruuuu     = B_dot_Ruuuu  + (B0_r.' * Ruuuu(:));

                        %% accumulate transverse basis functions
                        C_dot_C         = C_dot_C      + (C0_r.' * C0_r);
                        C_dot_Ruu_LL    = C_dot_Ruu_LL + (C0_r.' * Ruu_LL(:));
                        C_dot_Ruu_NN    = C_dot_Ruu_NN + (C0_r.' * Ruu_NN(:));
                        C_dot_Raa_LL    = C_dot_Raa_LL + (C0_r.' * Raa_LL(:));
                        C_dot_Raa_NN    = C_dot_Raa_NN + (C0_r.' * Raa_NN(:));
                        C_dot_Rau_LL    = C_dot_Rau_LL + (C0_r.' * Rau_LL(:));
                        C_dot_Rau_NN    = C_dot_Rau_NN + (C0_r.' * Rau_NN(:));

                        %% odd basis functions
                        D_dot_D         = D_dot_D      + (D0_r.' * D0_r);
                        D_dot_Rau_SS    = D_dot_Rau_SS + D0_r.' * Rau_SS(:);
                    end

                    %% accumulate in object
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
                    obj.DtD(:,:,ip) = obj.DtD(:,:,ip)   + D_dot_D;
                    obj.DtAU(:,ip)  = obj.DtAU(:,ip)    + D_dot_Rau_SS;
                    % higher order correlations
                    obj.BtUUU(:,ip) = obj.BtUUU(:,ip)   + B_dot_Ruuu;
                    obj.BtAUU(:,ip) = obj.BtAUU(:,ip)   + B_dot_Rauu;
                    obj.BtUUUU(:,ip)= obj.BtUUUU(:,ip)  + B_dot_Ruuuu;
                    
                    %% avoid duplicating effort
                    % avoid duplicating effort for
                    %       xp = pos(m) and xq = pos(n)
                    % with  xp = pos(n) and xq = pos(m)
                    continue;
                    ip1                 = obj.pairmap(n,m);
                    obj.BtB(:,:,ip1)    = obj.BtB(:,:,ip1)  + B_dot_B;
                    obj.BtUU(:,1,ip1)   = obj.BtUU(:,1,ip1) + B_dot_Ruu_LL;
                    obj.BtUU(:,2,ip1)   = obj.BtUU(:,2,ip1) + B_dot_Ruu_NN;
                    obj.BtAA(:,1,ip1)   = obj.BtAA(:,1,ip1) + B_dot_Raa_LL;
                    obj.BtAA(:,2,ip1)   = obj.BtAA(:,2,ip1) + B_dot_Raa_NN;
                    % 
                    obj.CtC(:,:,ip1)    = obj.CtC(:,:,ip1)  + C_dot_C;
                    obj.CtUU(:,1,ip1)   = obj.CtUU(:,1,ip1) + C_dot_Ruu_LL;
                    obj.CtUU(:,2,ip1)   = obj.CtUU(:,2,ip1) + C_dot_Ruu_NN;
                    obj.CtAA(:,1,ip1)   = obj.CtAA(:,1,ip1) + C_dot_Raa_LL;
                    obj.CtAA(:,2,ip1)   = obj.CtAA(:,2,ip1) + C_dot_Raa_NN;
                    % apply anti-symmetry of velocity-acceleration
                    % correlation in time
                    obj.BtAU(:,1,ip1)   = obj.BtAU(:,1,ip1) - B_dot_Rau_LL;
                    obj.BtAU(:,2,ip1)   = obj.BtAU(:,2,ip1) - B_dot_Rau_NN;
                    obj.CtAU(:,1,ip1)   = obj.CtAU(:,1,ip1) - C_dot_Rau_LL;
                    obj.CtAU(:,2,ip1)   = obj.CtAU(:,2,ip1) - C_dot_Rau_NN;
                    obj.DtD(:,:,ip1)    = obj.DtD(:,:,ip1)  + D_dot_D;
                    obj.DtAU(:,ip1)     = obj.DtAU(:,ip1)   - D_dot_Rau_SS;
                    % time symmetry not clear for higher order correlations?
                    % TODO: check this...
                    obj.BtUUU(:,ip1)    = obj.BtUUU(:,ip1)  + B_dot_Ruuu;
                    obj.BtAUU(:,ip1)    = obj.BtAUU(:,ip1)  + B_dot_Rauu;
                    obj.BtUUUU(:,ip1)   = obj.BtUUUU(:,ip1) + B_dot_Ruuuu;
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
            assert(isequal(obj.splineorder, obj.splineorder), 'order of spline must match');
            assert(isequal(obj.rvec, obj.rvec), 'radial coordinate must match');
            assert(isequal(obj.knots, obj.knots), 'knot points must match');
            assert(isequal(obj.n_covar, obj.n_covar), 'number of features/correlation functions must match');

            obj.u_var_sum   = obj.u_var_sum + obj.u_var_sum;
            obj.a_var_sum   = obj.a_var_sum + obj.a_var_sum;
            obj.au_var_sum  = obj.au_var_sum+ obj.au_var_sum;
            obj.n_var_sum   = obj.n_var_sum + obj.n_var_sum;

            obj.CtC         = obj.CtC   + obj.CtC;
            obj.CtUU        = obj.CtUU  + obj.CtUU;
            obj.CtAA        = obj.CtAA  + obj.CtAA;
            obj.CtAU        = obj.CtAU  + obj.CtAU;

            obj.BtB         = obj.BtB   + obj.BtB;
            obj.BtUU        = obj.BtUU  + obj.BtUU;
            obj.BtAA        = obj.BtAA  + obj.BtAA;
            obj.BtAU        = obj.BtAU  + obj.BtAU;
            % higher order terms
            obj.BtUUU       = obj.BtUUU + obj.BtUUU;
            obj.BtAUU       = obj.BtAUU + obj.BtAUU;
            obj.BtUUUU      = obj.BtUUUU+ obj.BtUUUU;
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
            BtB         = B0_r.' * B0_r; %#ok<*PROPLC> 
            Bt_RLL      = B0_r.' * RLL(:);
            Bt_RNN      = B0_r.' * RNN(:);
            
            options     = optimoptions('fmincon',...
                'MaxIterations', 1e5, ... 
                'MaxFunctionEvaluations', 1e6,...
                'Algorithm', 'interior-point', ...
                'SpecifyObjectiveGradient', true, ...
                'EnableFeasibilityMode', false,...
                'ConstraintTolerance', 1e-6, ...
                'Display', 'final-detailed');
            objective   = @(x)quadratic_objective(x,BtB,Bt_RLL);
            alpha_LL    = fmincon(objective, lsqminnorm(BtB,Bt_RLL), [], [], [B1_r0;], [0], [], [], [], options);

            objective   = @(x)quadratic_objective(x,BtB,Bt_RNN);
            alpha_NN    = fmincon(objective, lsqminnorm(BtB,Bt_RLL), [], [], [B1_r0;], [0], [], [], [], options);

            obj.alphaUU(:,1,ip) = alpha_LL;
            obj.alphaUU(:,2,ip) = alpha_NN;
            assert(obj.rvec(1)==0);
            obj.u_var           = RLL(1);% interpolate origin
        end

        %% fit correlation function to training data
        function fit(obj, lambda, posdef, skewsym)
            % fit(solenoidal)
            %
            % fit correlation function to training data
            %
            % Input:
            %   lambda      (1,1)   smoothness penalty, >=0
            %   posdef      (1,1)   logical
            %       flag indicating whether positive definite property
            %       should be enforced
            %   skewsym     (1,1)   logical
            %       flag indicating whether R_ua correlation is skew
            %       symmetric
            arguments
                obj         (1,1)   IsotropicTwoPointTwoTimeCorrelation
                lambda      (1,2)   double {mustBeNonnegative} = [0 0]
                posdef      (1,1)   logical = true
                skewsym     (1,1)   logical = false
            end
            obj.lambda      = lambda;
            %% fit variance
            obj.u_var       = obj.u_var_sum / obj.n_var_sum;
            obj.a_var       = obj.a_var_sum / obj.n_var_sum;
            obj.au_var      = obj.au_var_sum/ obj.n_var_sum;

            %% set up linear system to solve in time domain
            % longitudinal function for solenoidal vel field only
            RHS_uu_ll_ary   = cell(obj.n_covar,1);
            LHS_uu_ll_ary   = cell(obj.n_covar,1);
            % longitudinal and transverse for non-solenoidal auxiliary field
            RHS_aa_ln_ary      = cell(obj.n_covar,1);
            LHS_aa_ln_ary      = cell(obj.n_covar,1);
            % skew and longitudinal for cross correlation
            RHS_au_ll_ary   = cell(obj.n_covar,1);
            RHS_au_ss_ary   = cell(obj.n_covar,1);
            LHS_au_ll_ary   = cell(obj.n_covar,1);
            LHS_au_ss_ary   = cell(obj.n_covar,1);

            for c = 1 : obj.n_covar
                %% set up linear system
                % velocity-velocity 
                RHS_uu_ll   = obj.BtUU(:,1,c) + 2*obj.CtUU(:,2,c);
                LHS_uu_ll   = obj.BtB(:,:,c) + 2*obj.CtC(:,:,c);
                % acceleration-acceleration correlation
                RHS_aa_ln   = obj.BtAA(:,:,c);
                LHS_aa_ln   = obj.BtB(:,:,c);
                %RHS_aa      = obj.BtAA(:,1,c) + 2*obj.CtAA(:,2,c);
                %LHS_aa      = LHS_uu;
                
                % longitudinal part of velocity-accn correlation
                LHS_au_ll   = obj.BtB(:,:,c) + 2*obj.CtC(:,:,c);
                RHS_au_ll   = obj.BtAU(:,1,c) + 2*obj.CtAU(:,2,c);
                % skew symmetric part of velocity-acceleration correlation
                RHS_au_ss   = obj.DtAU(:,c);
                LHS_au_ss   = 2*obj.DtD(:,:,c);

                %% define smoothness penalty
                [kimat,kjmat]= ndgrid(obj.kappa, obj.kappa);
                k1mat       = min(kimat, kjmat);
                k2mat       = max(kimat, kjmat);
                %{
                Gamma_uu    = k1mat.^4 ./ k2mat * pi / 10;
                Gamma_uu(k2mat==0) = 0;
                Gamma_aa    = Gamma_uu;
                Gamma_au    = k1mat.^4 ./ k2mat * pi * 4 / 5;
                Gamma_au(k2mat==0) = 0;
                %}
                rfine       = refine(obj.rvec, 5);% increase grid resolution by 2^4 times
                B2_fine     = obj.sincbasis(rfine, 2);% second derivative
                B3_fine     = obj.sincbasis(rfine, 3);
                C2_fine     = 2*B2_fine + 1/2*rfine.*B3_fine;
                Gamma_uu    = zeros(obj.n_kappa, obj.n_kappa);
                Gamma_aa    = zeros(obj.n_kappa, obj.n_kappa);
                for i = 1 : obj.n_kappa
                    for j = 1 : obj.n_kappa
                        %r2 Gamma_uu(i,j) = trapz(rfine, B2_fine(:,i).*B2_fine(:,j) + 2*C2_fine(:,i).*C2_fine(:,j)); 
                        %r3 Gamma_uu(i,j) = trapz(rfine.^3/3, B2_fine(:,i).*B2_fine(:,j) + 2*C2_fine(:,i).*C2_fine(:,j)); %r3
                        Gamma_uu(i,j) = trapz(rfine.^3/3, B2_fine(:,i).*B2_fine(:,j) + 2*C2_fine(:,i).*C2_fine(:,j));
                        Gamma_aa(i,j) = trapz(rfine.^3/3, B2_fine(:,i).*B2_fine(:,j));
                    end
                end
                Gamma_au    = Gamma_uu;

                % add smoothness penalty
                LHS_uu_ll      = LHS_uu_ll + lambda(1) * Gamma_uu;
                LHS_aa_ln      = LHS_aa_ln + lambda(2) * Gamma_aa;
                LHS_au_ss   = LHS_au_ss + sqrt(lambda(1)*lambda(2)) * Gamma_au;
                LHS_au_ll   = LHS_au_ll + sqrt(lambda(1)*lambda(2)) * Gamma_au;

                %% store problem
                LHS_uu_ll_ary{c}= LHS_uu_ll;
                LHS_aa_ln_ary{c}= LHS_aa_ln;
                LHS_au_ss_ary{c}= LHS_au_ss;
                LHS_au_ll_ary{c}= LHS_au_ll;
                RHS_uu_ll_ary{c}= RHS_uu_ll;
                RHS_aa_ln_ary{c}= RHS_aa_ln;
                RHS_au_ll_ary{c}= RHS_au_ll;
                RHS_au_ss_ary{c}= RHS_au_ss;
            end

            %% construct big linear system in time
            RHS_uu_ll_time  = cell2mat(RHS_uu_ll_ary(:));
            RHS_aa_ln_time  = cell2mat(RHS_aa_ln_ary(:));
            RHS_au_ss_time  = cell2mat(RHS_au_ss_ary(:));
            RHS_au_ll_time  = cell2mat(RHS_au_ll_ary(:));

            LHS_uu_ll_time  = blkdiag(LHS_uu_ll_ary{:});
            LHS_aa_ln_time  = blkdiag(LHS_aa_ln_ary{:});
            LHS_au_ss_time  = blkdiag(LHS_au_ss_ary{:});
            LHS_au_ll_time  = blkdiag(LHS_au_ll_ary{:});
            
            %% define frequency coordinate
            dt          = mean(diff(obj.lags));
            omega       = (0 : (obj.n_covar-1)/2) / obj.n_covar * 2*pi/dt;
            if obj.n_covar==1
                omega   = 0;
            end
            n_omega     = length(omega);

            %% perform a change of basis from time to frequency domain
            % b_{ij} = cos(tau_i*omega_j) * a_ij
            freqbasis       = cos(omega(:) .* obj.lags);
            bigfreqbasis    = kron(freqbasis, speye(obj.n_kappa));
            LHS_uu_ll_freq  = bigfreqbasis * LHS_uu_ll_time * bigfreqbasis';
            RHS_uu_ll_freq  = bigfreqbasis * RHS_uu_ll_time;
            LHS_aa_ln_freq  = bigfreqbasis * LHS_aa_ln_time * bigfreqbasis';
            RHS_aa_ln_freq  = bigfreqbasis * RHS_aa_ln_time;
            LHS_au_ss_freq  = bigfreqbasis * LHS_au_ss_time * bigfreqbasis';
            RHS_au_ss_freq  = bigfreqbasis * RHS_au_ss_time;
            LHS_au_ll_freq  = bigfreqbasis * LHS_au_ll_time * bigfreqbasis';
            RHS_au_ll_freq  = bigfreqbasis * RHS_au_ll_time;
            
            %% define upper bound on energy
            A_bound     = kron(ones(1,n_omega), obj.sincbasis(0,0));
            b_bound_uu  = obj.u_var;
            b_bound_aa  = obj.a_var;

            %% solve for positive definite energy spectrum
            % solver options
            options     = optimoptions('fmincon',...
                'MaxIterations', 1e5, ... 
                'MaxFunctionEvaluations', 1e6,...
                'Algorithm', 'interior-point', ...
                'SpecifyObjectiveGradient', true, ...
                'EnableFeasibilityMode', false,...
                'ConstraintTolerance', 1e-6, ...
                'Display', 'final-detailed');

            % solve velocity-velocity correlation function
            fprintf('solving velocity-velocity correlation function:\n')
            dEuu_0      = lsqminnorm(LHS_uu_ll_freq, RHS_uu_ll_freq);
            if posdef
                dEuu_lb = zeros(size(dEuu_0));
            else
                dEuu_lb = [];
            end
            objective   = @(x) quadratic_objective(x, LHS_uu_ll_freq, RHS_uu_ll_freq);
            options.HessianFcn = @(x,lambda) (LHS_uu_ll_freq+LHS_uu_ll_freq');
            dEuu_ll_freq= fmincon(objective, dEuu_0(:), A_bound, b_bound_uu, [], [], dEuu_lb(:), [], [], options);
            
            %% solve acceleration-acceleration correlation
            fprintf('solving acceleration-acceleration correlation function:\n')
            dEaa_ll_0   = lsqminnorm(LHS_aa_ln_freq, RHS_aa_ln_freq(:,1));
            dEaa_nn_0   = lsqminnorm(LHS_aa_ln_freq, RHS_aa_ln_freq(:,2));
            if posdef
                dEaa_lb = zeros(size(dEaa_ll_0));
            else
                dEaa_lb = [];
            end
            % longitudinal correlation
            objective   = @(x) quadratic_objective(x, LHS_aa_ln_freq, RHS_aa_ln_freq(:,1));
            options.HessianFcn = @(x,lambda) (LHS_aa_ln_freq+LHS_aa_ln_freq');
            dEaa_ll_freq= fmincon(objective, dEaa_ll_0(:), A_bound, b_bound_aa, [], [], dEaa_lb(:), [], [], options);
            % transverse correlation
            objective   = @(x) quadratic_objective(x, LHS_aa_ln_freq, RHS_aa_ln_freq(:,2));
            dEaa_nn_freq= fmincon(objective, dEaa_nn_0(:), ...
                A_bound, b_bound_aa, ...
                A_bound, A_bound*dEaa_ll_freq, ...
                dEaa_lb(:), [], [], options);

            %% solve for cross correlation function
            % define basis function in time
            fprintf('solving velocity-acceleration correlation function:\n')
            % bounds on spectrum from cross-correlation
            A_ub        = (1:obj.n_kappa)' <= (1:obj.n_kappa);
            Euu_ll_freq = A_ub * reshape(dEuu_ll_freq, obj.n_kappa, n_omega);% cumulative sum over wavenumbers
            Euu_nn_freq = Euu_ll_freq/2;
            Eaa_ll_freq = A_ub * reshape(dEaa_ll_freq, obj.n_kappa, n_omega);
            Eaa_nn_freq = A_ub * reshape(dEaa_nn_freq, obj.n_kappa, n_omega);
            Eau_ll_ub   = sqrt(max(0, Euu_ll_freq .* Eaa_ll_freq));
            Eau_ss_ub   = sqrt(max(0, Euu_nn_freq .* Eaa_nn_freq));
            A_ub        = kron(eye(n_omega), A_ub);
            A_lb        = -A_ub;

            % skew symmetric component
            % solve minimisation problem without constraints
            dEau_ll_freq0= lsqminnorm(LHS_au_ll_freq, RHS_au_ll_freq);
            % solve minimisation problem with upper/lower bound constraints
            objective   = @(x) quadratic_objective(x, LHS_au_ll_freq, RHS_au_ll_freq);
            options.HessianFcn = @(x,lambda) (LHS_au_ll_freq+LHS_au_ll_freq');
            dEau_ll_freq= fmincon(objective, dEau_ll_freq0(:), [A_ub;A_lb], [Eau_ll_ub(:);Eau_ll_ub(:)], [], [], [], [], [], options);
            %dEau_ll_freq=dEau_ll_freq0;

            % skew symmetric component
            % solve minimisation problem without constraints
            dEau_ss_freq0= lsqminnorm(LHS_au_ss_freq, RHS_au_ss_freq);
            % solve minimisation problem with upper/lower bound constraints
            objective   = @(x) quadratic_objective(x, LHS_au_ss_freq, RHS_au_ss_freq);
            options.HessianFcn = @(x,lambda) (LHS_au_ss_freq+LHS_au_ss_freq');
            dEau_ss_freq= fmincon(objective, dEau_ss_freq0(:), [A_ub;A_lb], [Eau_ss_ub(:);Eau_ss_ub(:)], [], [], [], [], [], options);
            %dEau_freq   = dEau_freq0;
            
            %% convert solution back to time domain
            dEuu_ll_freq= reshape(dEuu_ll_freq, obj.n_kappa, n_omega);
            dEaa_ll_freq= reshape(dEaa_ll_freq, obj.n_kappa, n_omega);
            dEaa_nn_freq= reshape(dEaa_nn_freq, obj.n_kappa, n_omega);
            dEau_ll_freq= reshape(dEau_ll_freq, obj.n_kappa, n_omega);
            dEau_ss_freq= reshape(dEau_ss_freq, obj.n_kappa, n_omega);
            dEuu_ll_time= dEuu_ll_freq * freqbasis;
            dEaa_ll_time= dEaa_ll_freq * freqbasis;
            dEaa_nn_time= dEaa_nn_freq * freqbasis;
            dEau_ll_time= dEau_ll_freq * freqbasis;
            dEau_ss_time= dEau_ss_freq * freqbasis;

            %% evaluate correlation functions on large support
            bigrvec     = (-obj.n_kappa+1 : obj.n_kappa-1) * pi/obj.kappa(end);
            B0_bigr     = obj.sincbasis(bigrvec, 0);
            C0_bigr     = 1/2*(B0_bigr + obj.cosinebasis(bigrvec,0));
            Ruu_LL_bigr = B0_bigr * dEuu_ll_time;
            Ruu_NN_bigr = C0_bigr * dEuu_ll_time;
            Raa_LL_bigr = B0_bigr * dEaa_ll_time;
            Raa_NN_bigr = B0_bigr * dEaa_nn_time;

            %% solve for spline coefficients
            % refine spline grid
            rfine       = refine(obj.rvec,0)';
            obj.knots   = {augknt(rfine,obj.splineorder+1)};
            obj.n_knots = length(obj.knots{1});% number of spline basis function
            obj.n_basis = length(obj.knots{1}) - (obj.splineorder+1); 
            
            % evaluate correlation functions using sinc basis on fine grid
            B0_sinc     = obj.sincbasis(rfine, 0);
            B1_sinc     = obj.sincbasis(rfine([1 end]), 1);
            B2_sinc     = obj.sincbasis(rfine([1 end]), 2);
            C0_sinc     = 1/2*(B0_sinc + obj.cosinebasis(rfine, 0));
            C1_sinc     = 1/2*(B1_sinc + obj.cosinebasis(rfine([1 end]), 1));
            C2_sinc     = 1/2*(B2_sinc + obj.cosinebasis(rfine(1), 2));
            
            % velocity correlation function
            Ruu_LL_r    = B0_sinc * dEuu_ll_time;% longitudinal correlation function at each r
            Ruu_NN_r    = C0_sinc * dEuu_ll_time;% transverse correlation function at each r
            Ruu_LL_dr   = B1_sinc * dEuu_ll_time;% first derivative at r=0
            Ruu_NN_dr   = C1_sinc * dEuu_ll_time;% 
            Ruu_LL_drdr = B2_sinc * dEuu_ll_time;% second derivative at r=0
            Ruu_NN_drdr = C2_sinc * dEuu_ll_time;
            % acceleration correlation function
            Raa_LL_r    = B0_sinc * dEaa_ll_time;
            Raa_NN_r    = B0_sinc * dEaa_nn_time;
            Raa_LL_dr   = B1_sinc * dEaa_ll_time;
            Raa_NN_dr   = B1_sinc * dEaa_nn_time;
            Raa_LL_drdr = B2_sinc * dEaa_ll_time;
            Raa_NN_drdr = B2_sinc * dEaa_nn_time;
            % velocity-acceleration correlation function
            D0_sine     = obj.sinebasis(rfine, 0);
            D1_sine     = obj.sinebasis(rfine([1 end]), 1);
            D2_sine     = obj.sinebasis(rfine([1 end]), 2);
            Rau_SS_r    = D0_sine * dEau_ss_time;% (odd) basis function for skew symmetric correlation evaluated at each r
            Rau_SS_dr   = D1_sine * dEau_ss_time;% first derivative at end points
            Rau_SS_drdr = D2_sine * dEau_ss_time;% second derivative at end points
            Rau_LL_r    = B0_sinc * dEau_ll_time;
            Rau_LL_dr   = B1_sinc * dEau_ll_time;
            Rau_NN_r    = C0_sinc * dEau_ll_time;
            Rau_NN_dr   = C1_sinc * dEau_ll_time;

            % evaluate spline coefficients using boundary condition at 
            % RLL'(0) = 0, RLL''(0) = xx, RLL(r) = yy
            B0_r        = obj.splinebasis(rfine, 0);
            B1_0        = obj.splinebasis(rfine([1 end]), 1);
            B2_0        = obj.splinebasis(rfine([1 end]), 2);
            Ruu_LL      = lsqminnorm([B0_r; B1_0], [Ruu_LL_r; Ruu_LL_dr]);
            Ruu_NN      = lsqminnorm([B0_r; B1_0], [Ruu_NN_r; Ruu_NN_dr]);
            Raa_LL      = lsqminnorm([B0_r; B1_0], [Raa_LL_r; Raa_LL_dr]);
            Raa_NN      = lsqminnorm([B0_r; B1_0], [Raa_NN_r; Raa_NN_dr]);
            Rau_LL      = lsqminnorm([B0_r; B1_0], [Rau_LL_r; Rau_LL_dr]);
            Rau_NN      = lsqminnorm([B0_r; B1_0], [Rau_NN_r; Rau_NN_dr]);
            Rau_SS      = lsqminnorm([B0_r; B2_0], [Rau_SS_r; Rau_SS_drdr]);
            
            %% store 
            obj.alphaUU = zeros(obj.n_basis, 2, obj.n_covar);
            obj.alphaAA = zeros(obj.n_basis, 2, obj.n_covar);
            obj.alphaAU = zeros(obj.n_basis, 3, obj.n_covar);
            obj.alphaUU(:,1,:) = permute(Ruu_LL, [1 3 2]);
            obj.alphaUU(:,2,:) = permute(Ruu_NN, [1 3 2]);
            obj.alphaAA(:,1,:) = permute(Raa_LL, [1 3 2]);
            obj.alphaAA(:,2,:) = permute(Raa_NN, [1 3 2]);
            if skewsym
                obj.alphaAU(:,3,:) = permute(Rau_SS, [1 3 2]);
            else
                obj.alphaAU(:,1,:) = permute(Rau_LL, [1 3 2]);
                obj.alphaAU(:,2,:) = permute(Rau_NN, [1 3 2]);
            end
        end

        %% apply window function to correlation
        function window(obj, windfun, radius)
            assert(obj.n_covar==1,'only implemented for M=1');
            %% evaluate longitudinal autocorrelation function
            B0_r    = obj.splinebasis(obj.rvec,0);
            B1_r    = obj.splinebasis(obj.rvec,1);
            RLL     = B0_r * obj.alphaUU(:,1);
            RLL1    = B1_r * obj.alphaUU(:,1);
            %% evaluate windowed correlation function
            % must satisfy mass continuity
            [w,dwdr]= windfun(obj.rvec(:), radius);
            RLL_wind= RLL .* w;
            RNN_wind= RLL .* w + 1/2*obj.rvec(:).*(RLL1.*w + RLL.*dwdr);
            %% solve for spline coefficients
            B1_r0   = obj.splinebasis(0,1);
            B3_r0   = obj.splinebasis(0,3);
            alpha_LL= lsqminnorm([B0_r;B1_r0], [RLL_wind;0]);
            alpha_NN= lsqminnorm([B0_r;B1_r0], [RNN_wind;0]);
            obj.alphaUU=cat(2, alpha_LL, alpha_NN);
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
        function [RLL, RNN, RSS] = correlation(obj, ri, derivative, m, n, property)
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
            RSS     = zeros(n_ri,npairs);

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
                elseif strcmpi(property, 'AU') 
                    RLL(:,n) = Bn_r * obj.alphaAU(:,1,ip);
                    RNN(:,n) = Bn_r * obj.alphaAU(:,2,ip);
                    RSS(:,n) =+Bn_r * obj.alphaAU(:,3,ip);
                elseif strcmpi(property, 'UA')
                    RLL(:,n) = Bn_r * obj.alphaAU(:,1,ip);
                    RNN(:,n) = Bn_r * obj.alphaAU(:,2,ip);
                    RSS(:,n) =-Bn_r * obj.alphaAU(:,3,ip);% note change of sign
                else
                    error('unrecognised correlation function %s', property);
                end
            end
        end

        %% covariance tensor
        function R_mnpq = covarianceTensor(obj, xp, xq, m, n, deriv, property)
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
                property    (1,:) = 'UU' % 
            end
            P           = size(xp, 2);
            Q           = size(xq, 2);
            assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
            assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);

            %% evaluate pairwise displacement
            % unit vector of displacement
            %delta_pq    = xp(:,pp) - xq(:,qq);
            % 30/08/2024 flip sign? check later...
            delta_pq    = reshape(xq, [3 1 Q]) - xp;%xp - reshape(xq, [3 1 Q]);
            delta_pq    = delta_pq(:,:);
            r           = sqrt(sum(delta_pq.^2,1));
            rhat        = delta_pq ./ r;
            clear delta_pq;
            rhat(:,r==0)= 0; % fix divide by zero error at r=0
            rhat        = reshape(rhat, [3 P 1 Q]);
            rirj        = rhat .* permute(rhat, [3 2 1 4]);%(3,P,3,Q)
            delta_ij    = reshape(eye(3), [3 1 3 1]);
            
            eijk_rk     = skew(rhat);% 3 3 P 1 Q
            eijk_rk     = permute(eijk_rk, [1 3 2 5 4]);% 3 P 3 Q

            %% evaluate correlation
            derivorder  = sum(deriv);
            switch derivorder
            case 0
                [RLL, RNN, RSS] = obj.correlation(r, 0, m, n, property);
                RLL         = reshape(RLL, [1 P 1 Q]);
                RNN         = reshape(RNN, [1 P 1 Q]);
                RSS         = reshape(RSS, [1 P 1 Q]);
                R_mnpq      = rirj .* (RLL-RNN) + delta_ij .* RNN + eijk_rk .* RSS;
            case 1
                error('TODO: fix ordering');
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