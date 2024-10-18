classdef IsotropicTwoPointTwoTimeCorrelation < TwoPointTwoTimeCorrelation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % IsotropicTwoPointTwoTimeCorrelation
    % extends TwoPointTwoTimeCorrelation
    % 
    % a class to construct a two point, two time correlation
    % function from scattered data, for a homogeneous and isotropic flow
    %
    properties
        x1vec       (1,:)   double = [];% spatial coordinate
        x2vec       (1,:)   double = [];
        x3vec       (1,:)   double = [];
        k1vec       (1,:)   double = [];% wavenumber coordinate
        k2vec       (1,:)   double = [];
        k3vec       (1,:)   double = [];
        kvec3D      (1,:)   double = [];% wavenumber coordinate for 3D spectrum
        wvec        (1,:)   double = [];% frequency coordinate
        kmat        (:,:)   double = 0; % wavenumber coordinate
        nkappa      (1,1)   double = 0; % number of wavenumbers
        domain      (1,4)   double = [2*pi 2*pi 2*pi 1];
        n_x         (1,3)   double = [1 1 1];% 
        n_t         (1,1)   double = 1;

        cospectrum  (:,:,:,:,:,:)   double = 0;% velocity cospectrum tensor
        RDF         (:,:,:,:)       double = 0;% radial distribution function
        nPairsAdded (1,1)   double = 0; % number of particle pairs added

        rvec        (1,:)   double = [];% radial coordinate (break points) at which correlation function is sampled
        n_r         (1,1)   double = 0; % number of break points
        alphaUU     (:,2,:) double = 0;% spline coefficients for basis functions for velocity-velocity correlation
        alphaAU     (:,2,:) double = 0;% spline coefficients for basis functions for velocity-acceleration correlation
        alphaAA     (:,2,:) double = 0;% spline coefficients for basis functions for acceleration-acceleration correlation
    end

    methods
        %% constructor
        function obj = IsotropicTwoPointTwoTimeCorrelation(x1, x2, x3, tau)
            % default arguments
            arguments
                x1          (1,:)   double  {issorted(x1 , 'strictascend')}
                x2          (1,:)   double  {issorted(x2 , 'strictascend')}
                x3          (1,:)   double  {issorted(x3 , 'strictascend')}
                tau         (1,:)   double  {issorted(tau, 'strictascend')} = 0
            end
            
            %% define relative space and time coordinates
            x1          = x1-x1(1);
            x2          = x2-x2(1);
            x3          = x3-x3(1);
            dx1         = mean(diff(x1));
            dx2         = mean(diff(x2));
            dx3         = mean(diff(x3));
            x1          = [-x1(end:-1:1)-dx1, x1];
            x2          = [-x2(end:-1:1)-dx2, x2];
            x3          = [-x3(end:-1:1)-dx3, x3];
            tau         = tau-tau(1);
            tau         = [-tau(end:-1:2), tau];
            n_x1        = length(x1);
            n_x2        = length(x2);
            n_x3        = length(x3);
            n_t         = length(tau);
            assert(mod(n_x1,2)==0,'expected x1 dimension to be even');
            % base class constructor
            obj         = obj@TwoPointTwoTimeCorrelation(tau);
            obj.x1vec   = x1;
            obj.x2vec   = x2;
            obj.x3vec   = x3;
            obj.n_x     = [n_x1 n_x2 n_x3];
            obj.n_t     = n_t;
            L1          = mean(diff(x1)) * length(x1);
            L2          = mean(diff(x2)) * length(x2);
            L3          = mean(diff(x3)) * length(x3);
            T           = mean(diff(tau)) * length(tau);
            obj.domain  = [L1 L2 L3 T];
            
            %% define wavenumber axes for fitting data spectrally
            obj.wvec    = [0:floor( n_t/2), -ceil( n_t/2)+1:-1] * 2*pi/T;
            [~,obj.k1vec,obj.k2vec,obj.k3vec] = nufft3grid(1, [0 0 0], obj.n_x, obj.domain(1:3));
            % assign longest wavenumber vector as kvec
            [~,imax]    = max(obj.n_x);
            kvec        = {obj.k1vec,obj.k2vec,obj.k3vec};
            xvec        = {obj.x1vec, obj.x2vec, obj.x3vec};
            obj.kvec3D  = kvec{imax};
            obj.kvec3D  = uniquetol(abs(obj.kvec3D),1e-6);
            obj.kvec3D  = obj.kvec3D(:,obj.kvec3D>0);% ensure positive
            
            %% specify corresponding radial coordinate system
            rvec        = xvec{imax};
            rvec        = rvec(rvec>=0);
            obj.rvec    = rvec;
            obj.n_r     = length(rvec);
            % define knot vector for spline basis
            k           = obj.splineorder+1;
            obj.knots   = {augknt(rvec,k)};
            % number of spline basis functions
            obj.n_knots = length(obj.knots{1});
            obj.n_basis = length(obj.knots{1}) - k; 

            %% pre allocate memory for spline coefficients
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

            %%
            assert(M==1,'can only handle single time for now');
            pos=pos{1}';
            vel=vel{1}';
            acc=acc{1}';
            ind=ind{1}';
            excludeself=true;

            %% evaluate nonuniform fourier transform
            weights          = ones(size(pos,1), 1);
            [w_hat,k1,k2,k3] = nufft3grid(weights, pos, obj.n_x, obj.domain(1:3));
            assert(isequal(k1, obj.k1vec), 'expected wavenumber vector in x1 dimension to match');
            assert(isequal(k2, obj.k2vec), 'expected wavenumber vector in x2 dimension to match');
            assert(isequal(k3, obj.k3vec), 'expected wavenumber vector in x3 dimension to match');
            % weight by velocity
            ui_hat          = zeros([obj.n_x obj.n_t 3]);
            for m = 1 : 3
                ui_hat(:,:,:,:,m) = nufft3grid(vel(:,m), pos, obj.n_x, obj.domain(1:3));
            end

            %% accumulate pair distribution function
            RDF             = w_hat .* conj(w_hat);
            RDF             = RDF - P*excludeself;  % exclude self contribution
            nPairsAdded     = P*(P-1*excludeself);  % number of pairs excluding self
            obj.RDF         = obj.RDF + RDF;
            obj.nPairsAdded = obj.nPairsAdded + nPairsAdded;

            %% accumulate velocity cospectrum
            cospectrum      = conj(ui_hat) .* permute(ui_hat, [1 2 3 4 6 5]); %#ok<*PROPLC> 
            cospectrum_self = shiftdim(sum(vel .* permute(vel, [1 3 2]), 1), -3);
            cospectrum      = cospectrum - cospectrum_self*excludeself;
            obj.cospectrum  = obj.cospectrum + cospectrum;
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

            obj.cospectrum  = obj.cospectrum + correlation.cospectrum;
            obj.RDF         = obj.RDF + correlation.RDF;
            obj.nPairsAdded = obj.nPairsAdded + correlation.nPairsAdded;
        end

        %% fit correlation function to training data
        function fit(obj)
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
            end
            
            %% solve for pair distribution function
            % evaluate pair distribution in x1, x2, x3 direction
            % rdf_yz should be separable as rdf_yz = rdf_y .* rdf_z
            RDF             = obj.RDF/obj.nPairsAdded; %#ok<*PROP> 
            rdf_x_grid      = ifft(RDF(:,1,1,1), [], 1, 'symmetric');
            rdf_y_grid      = ifft(RDF(1,:,1,1), [], 2, 'symmetric');
            rdf_z_grid      = ifft(RDF(1,1,:,1), [], 3, 'symmetric');
            rdf_t_grid      = ifft(RDF(1,1,1,:), [], 4, 'symmetric');

            %% solve for velocity covariance
            % inverse transform, compensating for pair density
            covariance      = obj.cospectrum/obj.nPairsAdded;
            covariance      = ifft(covariance, [], 4) ./ rdf_t_grid;
            covariance      = ifft(covariance, [], 3) ./ rdf_z_grid;
            covariance      = ifft(covariance, [], 2) ./ rdf_y_grid;
            covariance      = ifft(covariance, [], 1, 'symmetric') ./ rdf_x_grid;
            Rij0            = squeeze(covariance(1,1,1,1,:,:));

            %% estimate isotropic cospectrum
            cospectrum      = fft(fft(fft(fft(covariance,[],1),[],2),[],3),[],4);
            [k1m,k2m,k3m]   = ndgrid(obj.k1vec, obj.k2vec, obj.k3vec);
            k               = sqrt(k1m.^2 + k2m.^2 + k3m.^2);
            khat            = cat(5, k1m, k2m, k3m) ./ max(eps, k);
            Pij             = shiftdim(eye(3), -4) - khat.*permute(khat, [1 2 3 4 6 5]);
            Phi_k           = 1/2*sum(cospectrum.*Pij, [5 6]);
            Phi_kk          = 1/2*(cospectrum(:,:,:,:,1,1) + cospectrum(:,:,:,:,2,2) + cospectrum(:,:,:,:,3,3));
            % do a spline fit to data Phi(k)
            knts            = augknt(obj.kvec3D,2);
            [ksorted,order] = sort(k(:),'ascend');
            B0_linear       = spcol(knts, 2, ksorted, 'sparse', 'noderiv');
            B0_linear       = B0_linear(order,:);
            BtB             = B0_linear.'*B0_linear;
            BtY             = B0_linear.'*abs(Phi_k(:));
            coefs           = lsqnonneg(BtB, BtY);
            %coefs           = BtB\BtY;
            B0_grid         = spcol(knts, 2, obj.kvec3D, 'sparse', 'noderiv');
            E3D_0           = B0_grid * coefs;
            E3D_0(obj.kvec3D==0,:) = 0;% zero wavenumber must have zero energy
            E3D_0=max(0,E3D_0);% must be non-negative

            %% solve for isotropic cospectrum with least squares
            rho_xyzt        = rdf_x_grid.*rdf_y_grid.*rdf_z_grid.*rdf_t_grid;
            % zero weight for displacements outside of sphere
            [x1m,x2m,x3m]=ndgrid(obj.x1vec,obj.x2vec,obj.x3vec);
            r               = sqrt(x1m.^2+x2m.^2+x3m.^2);
            r               = ifftshift(r);
            rmax            = max([obj.x1vec,obj.x2vec,obj.x3vec]);
            rho_xyzt        = rho_xyzt .* (r<=rmax);

            rho_xyzt(1)     = sum(rho_xyzt,'all');
            rho_xyzt        = rho_xyzt / mean(rho_xyzt,'all');%norm mean of weights to one
            

%             E3D_0           = 1 ./ (4*pi*obj.kvec3D(:).^2);
%             E3D_0(obj.kvec3D==0,1)=0;
%             isotropic       = isotropicspectrum(E3D_0, obj.kvec3D, obj.k1vec, obj.k2vec, obj.k3vec);
%             isotropic       = ifft(ifft(ifft(ifft(isotropic,[],4),[],3),[],2),[],1,'symmetric');
%             E3D_0           = E3D_0 * trace(Rij0) / trace(squeeze(isotropic(1,1,1,1,:,:)));
            lb              = zeros(size(E3D_0));
            ub              =   inf(size(E3D_0));
            ub(obj.kvec3D==0,:)= 0;% E(0, w) = 0
            objective       = @(E) isotropicresidual(E,obj.kvec3D,obj.k1vec,obj.k2vec,obj.k3vec,obj.wvec,cospectrum,rho_xyzt);
            opts            = optimoptions('fmincon',...
                'Algorithm','interior-point', ...
                'Display','iter',...
                'MaxIterations',100,...
                'SpecifyObjectiveGradient',true);
            E3D             = fmincon(objective, E3D_0(:),[],[],[],[],lb(:),ub(:),[],opts);
            E3D             = reshape(E3D, length(obj.kvec3D), obj.n_t);

            %% evaluate isotropic solution
            isotropic       = isotropicspectrum(E3D, obj.kvec3D, obj.k1vec, obj.k2vec, obj.k3vec);
            isotropic       = ifft(isotropic, [], 4);
            isotropic       = ifft(isotropic, [], 3);
            isotropic       = ifft(isotropic, [], 2);
            isotropic       = ifft(isotropic, [], 1, 'symmetric');
            R_LL            = squeeze(isotropic(:,1,1,:,1,1));% longitudinal correlation
            R_NN            = squeeze(isotropic(:,1,1,:,2,2));% transverse correlation

            %% debug
            Rij0=squeeze(covariance(1,1,1,1,:,:));
            figure(1000);
            clf;
            subplot(1,2,1);
            hold on;
            plot(obj.x1vec, fftshift(covariance(:,1,1,1,1,1)), 'o-');
            plot(obj.x1vec, fftshift(covariance(1,:,1,1,2,2)), 's-');
            plot(obj.x1vec, squeeze(fftshift(covariance(1,1,:,1,3,3))), 'd-');
            plot(obj.x1vec, fftshift(R_LL), 'k-', 'linewidth', 2);
            pbaspect([4/3 1 1]);
            xlabel('$x$','interpreter','latex','fontsize',20);
            ylabel('$f(x)$','interpreter','latex','fontsize',20);
            set(gca,'ticklabelinterpreter','latex','fontsize',20);
            xlim(obj.x1vec([1 end]))

            subplot(1,2,2);
            hold on;
            plot(obj.x1vec, fftshift(covariance(:,1,1,1,2,2)), 'o-');
            plot(obj.x1vec, fftshift(covariance(:,1,1,1,3,3)), 'o-');
            plot(obj.x1vec, fftshift(covariance(1,:,1,1,1,1)), 's-');
            plot(obj.x1vec, fftshift(covariance(1,:,1,1,3,3)), 's-');
            plot(obj.x1vec, squeeze(fftshift(covariance(1,1,:,1,1,1))), 'd-');
            plot(obj.x1vec, squeeze(fftshift(covariance(1,1,:,1,2,2))), 'd-');
            plot(obj.x1vec, fftshift(R_NN), 'k-', 'linewidth', 2);
            pbaspect([4/3 1 1]);
            xlabel('$x$','interpreter','latex','fontsize',20);
            ylabel('$g(x)$','interpreter','latex','fontsize',20);
            set(gca,'ticklabelinterpreter','latex','fontsize',20);
                        xlim(obj.x1vec([1 end]))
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