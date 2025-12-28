classdef ChannelGPTest < matlab.unittest.TestCase
    properties
        gpmodel
        x1
        x2
        x3
        n_x1
        n_x2
        n_x3
        tau
    end

    properties (TestParameter)
        Approximate = {false, true};
        Orientation = {1, 2, 3};
    end
    
    methods (TestClassSetup)
        function setup(testCase)
            %% Initialize grid
            % Define grid sizes
            testCase.n_x1 = 33;
            testCase.n_x2 = 16;
            testCase.n_x3 = 16;
            testCase.tau = 0;
            % Define grid
            testCase.x1 = linspace(0, 2*pi, testCase.n_x1);
            testCase.x2 = linspace(0, 2*pi*(testCase.n_x2-1)/(2*testCase.n_x2-1), testCase.n_x2);
            testCase.x3 = linspace(0, 2*pi*(testCase.n_x3-1)/(2*testCase.n_x3-1), testCase.n_x3);
            
            %% Initialize ChannelGP
            testCase.gpmodel = ChannelGP(testCase.x1, testCase.x2, testCase.x3, [], testCase.tau);
            testCase.gpmodel.Solenoidal=true;
            testCase.gpmodel.NoSlipBC=false;
            testCase.gpmodel.PeriodicBC=true;
            testCase.gpmodel.nu=0;
            % get sizes, these will be useful later
            n_spline    = testCase.gpmodel.n_basis(1);
            n_k2        = testCase.gpmodel.n_k2;
            n_k3        = testCase.gpmodel.n_k3;

            %% Create a random mean flow field
            testCase.gpmodel.CtY_U = randn(testCase.gpmodel.n_basis(1), 3); % random spline coefficients
            % testCase.gpmodel.CtY_U(:,1) = 0; % mean wall normal component must be zero to satisfy continuity
            testCase.gpmodel.CtC_U = eye(n_spline);
            testCase.gpmodel.fitMeanFlow(0);

            %% Create a random positive definite kernel factorisation
            % create random Cholesky factor
            kernelFactor = randn(3*n_spline, 3*n_spline, n_k2, n_k3) ...
                         + 1i * randn(3*n_spline, 3*n_spline, n_k2, n_k3);
            kernelFactor = pagemtimes(kernelFactor, 'none', kernelFactor, 'ctranspose');
            for ik2 = 1 : n_k2
                for ik3 = 1 : n_k3
                    K = kernelFactor(:,:,ik2,ik3);
                    K = 1/2*(K+K');
                    [L,p] = chol(K, 'lower');
                    assert(p==0,'cholesky decomposition failed');
                    kernelFactor(:,:,ik2,ik3)=L;
                end
            end
            kernelFactor = 0.5 * (kernelFactor + kernelFactor(:,:,[1 end:-1:2],[1 end:-1:2])); % ensure real valued field
            % add a bit of filtering to make it spatially smooth in r2-r3 directions
            [k2m,k3m]   = ndgrid(testCase.gpmodel.k2vec, testCase.gpmodel.k3vec);
            domain_size = testCase.gpmodel.domain;
            filterScale = domain_size([2 3]) / 4;
            G_k         = exp(-k2m.^2*filterScale(1)^2 - k3m.^2*filterScale(2)^2);
            kernelFactor= kernelFactor .* shiftdim(G_k, -2);
            % assign to channelGP object
            testCase.gpmodel.kernelFactor = kernelFactor;
        end
    end
    
    methods (Test)
        function testAccelerationField3D(testCase, Orientation)
            % testAccelerationField3D
            % test the accelerationField method of ChannelGP class
            % using a 3D Taylor-Green vortex initial condition

            %% define grid
            gp          = testCase.gpmodel;
            x1vec       = gp.x1vec;
            x2vec       = gp.r2vec - gp.r2vec(1); % shift so that 0 is at the start
            x3vec       = gp.r3vec - gp.r3vec(1); % shift so that 0 is at the start
            [x1m,x2m,x3m] = ndgrid(x1vec, x2vec, x3vec);
            xquery      = [x1m(:)'; x2m(:)'; x3m(:)']; % 3, n_x1*n_x2*n_x3

            %% Define Taylor green vortex initial condition
            kappa      = 2*pi./gp.domain; % wavenumbers in each direction
            switch(Orientation)
                case 1
                    ABC = [0 1/kappa(2) -1/kappa(3)];
                case 2
                    ABC = [1/kappa(1) 0 -1/kappa(3)];
                case 3
                    ABC = [1/kappa(1) -1/kappa(2) 0];
            end
            % A*a + B*b + C*c = 0
            [U0,p,gradp,del2U] = taylorgreen(xquery, ABC, kappa);
            
            % reshape to 3D arrays
            U0          = reshape(U0, [3 size(x1m)]);   % 3,n_x1,n_x2,n_x3
            p           = reshape(p, [size(x1m)]);      % n_x1,n_x2,n_x3
            gradp       = reshape(gradp, [3 size(x1m)]);% 3,n_x1,n_x2,n_x3
            del2U       = reshape(del2U, [3 size(x1m)]);% 3,n_x1,n_x2,n_x3
            a_ref       = -gradp + gp.nu*del2U;       % 3,n_x1,n_x2,n_x3
            
            %% convert initial condition to weights
            Phi0        = gp.splinebasis(x1vec, 0); % zeroth derivative (basis splines) on grid
            % combine with derivative sampled on end points
            Phi0_inv    = full(inv(Phi0));
            U0_weights  = pagemtimes(Phi0_inv, 'none', U0, 'transpose'); % n_spline,3,n_x2,n_x3
            U0_weights  = fft(fft(U0_weights,[],4),[],3); % n_spline,3,n_k2,n_k3
            U0_weights  = conj(U0_weights);

            %% check we recover original field
            U0_test     = gp.designMatrixProduct(U0_weights, xquery);
            U0_test     = reshape(U0_test, [3 size(x1m)]);
            testCase.verifyEqual(U0_test, U0, 'AbsTol', 1e-4, ...
                'Velocity field initial condition should match reference solution');

            %% compute acceleration using ChannelGP method
            a_test      = gp.acceleration(xquery, U0_weights);
            a_test      = reshape(a_test, [3 size(x1m)]); % 3,n_x1,n_x2,n_x3
            a_res       = a_test-a_ref;
            
            %% compare to reference solution
            testCase.verifyEqual(a_test, a_ref, 'AbsTol', 2e-3, ...
                'Acceleration field should match reference solution for Taylor-Green vortex initial condition');
        
            return;

            %% check divergence of residual
            % compute ugradu from weights
            Dx1_operator= full(Phi1 * inv(Phi0));
            Dx2_operator= reshape(1i * gp.k2vec, [1,1,gp.n_k2,1]);
            Dx3_operator= reshape(1i * gp.k3vec, [1,1,1,gp.n_k3]);
            % compute dUdx, dUdy and dUdz
            dUdx_test   = pagetranspose(pagemtimes(Dx1_operator, 'none', U0, 'transpose'));
            dUdy_test   = ifft(Dx2_operator .* fft(U0,[],3), [], 3, 'symmetric');
            dUdz_test   = ifft(Dx3_operator .* fft(U0,[],4), [], 4, 'symmetric');
            ugradu_test = U0(1,:,:,:).*dUdx_test + U0(2,:,:,:).*dUdy_test + U0(3,:,:,:).*dUdz_test;

            dudt_ref   = -ugradu_ref + a_ref;
            dudt_test  = -ugradu_test + a_test;
            dudt_test_perm  = permute(dudt_ref, [2 1 3 4]);
            div_dudt = pagemtimes(Dx1_operator, dudt_test_perm(:,1,:,:)) ...
                  + ifft(Dx2_operator .* fft(dudt_test_perm(:,2,:,:), [], 3), [], 3, 'symmetric') ...
                  + ifft(Dx3_operator .* fft(dudt_test_perm(:,3,:,:), [], 4), [], 4, 'symmetric');
            fprintf('max |dudt| = %g\n', max(abs(dudt_test(:))));
            fprintf('max |div (dudt)| = %g\n', max(abs(div_dudt(:))));
            
            %% debug plot
            figure(Orientation);
            clf;
            tiledlayout(3,3);
            [X1,X2,X3] = ndgrid(x1vec,x2vec,x3vec);
            iz=8;
            rms(a_res(:))

            for c = 1 : 3
                nexttile;
                pcolor(x1vec, x2vec, squeeze(a_ref(c,:,:,iz))');
                axis equal tight xy;
                %shading interp;
                xlabel('$x_1$','interpreter','latex');
                ylabel('$x_2$','interpreter','latex');
                title(sprintf('$a_%d, ref$', c))
                colorbar;
    
                nexttile;
                pcolor(x1vec, x2vec, squeeze(a_test(c,:,:,iz))');
                xlabel('$x_1$','interpreter','latex');
                ylabel('$x_2$','interpreter','latex');
                axis equal tight xy;
                %shading interp;
                colorbar;
                title(sprintf('$a_%d, test$', c))


                nexttile;
                pcolor(x1vec, x2vec, squeeze(a_res(c,:,:,iz))');
                xlabel('$x_1$','interpreter','latex');
                ylabel('$x_2$','interpreter','latex');
                axis equal tight xy;
                %shading interp;
                colorbar;
                title(sprintf('$a_%d, residual$', c))
            end

            %% nexttile;
            figure(10);
            clf;
            for c=1:3
                plot(a_ref(c,:), a_test(c,:), '.');
                hold on;
            end
            hold on;
            plot([-1 1]*.4, [-1 1]*.4,'k-');
            pbaspect([1 1 1]);
            %plot3(xquery(2,:), xquery(3,:), a_ref(2,:), '.')
            %hold on
            %plot3(xquery(2,:), xquery(3,:), a_test(2,:), 'o')
        end

        function testAccelerationField2D(testCase, Orientation)
            % testAccelerationField
            % test the accelerationField method of ChannelGP class
            % using a 2D Taylor-Green vortex initial condition
            % for which the acceleration can be computed analytically
            % and our numerical scheme should be able to match to spectral accuracy

            %% define grid
            gp          = testCase.gpmodel;
            x1vec       = gp.x1vec;
            x2vec       = gp.r2vec - gp.r2vec(1); % shift so that 0 is at the start
            x3vec       = gp.r3vec - gp.r3vec(1); % shift so that 0 is at the start
            [x1m,x2m,x3m] = ndgrid(x1vec, x2vec, x3vec);
            xquery      = [x1m(:)'; x2m(:)'; x3m(:)']; % 3, n_x1*n_x2*n_x3

            %% Define 2D Taylor vortex initial condition
            A          = 1;
            switch(Orientation)
                case 1
                    kappa       = [2*pi/gp.domain(1); 2*pi/gp.domain(2)]; % wavenumbers in x1 and x2 directions
                    [U0,p,gradp,del2U] = taylorvortex2d(xquery([1 2],:), A, kappa, gp.nu, 0);
                    proj        = [1 0; 0 1; 0 0];
                case 2
                    kappa       = [2*pi/gp.domain(1); 2*pi/gp.domain(3)]; % wavenumbers in x1 and x3 directions
                    [U0,p,gradp,del2U] = taylorvortex2d(xquery([1 3],:), A, kappa, gp.nu, 0);
                    proj        = [1 0; 0 0; 0 1];
                case 3
                    kappa       = [2*pi/gp.domain(2); 2*pi/gp.domain(3)]; % wavenumbers in x2 and x3 directions
                    [U0,p,gradp,del2U] = taylorvortex2d(xquery([2 3],:), A, kappa, gp.nu, 0);
                    proj        = [0 0; 1 0; 0 1];
            end
            % project from 2D vortex to 3D field
            U0          = proj*U0;    % add zero x1 component
            gradp       = proj*gradp; % add zero x1 component
            del2U       = proj*del2U; % add zero x1 component

            % reshape to 3D arrays
            U0          = reshape(U0, [3 size(x1m)]);   % 3,n_x1,n_x2,n_x3
            p           = reshape(p, [size(x1m)]);      % n_x1,n_x2,n_x3
            gradp       = reshape(gradp, [3 size(x1m)]);% 3,n_x1,n_x2,n_x3
            del2U       = reshape(del2U, [3 size(x1m)]);% 3,n_x1,n_x2,n_x3
            a_ref       = -gradp + del2U;       % 3,n_x1,n_x2,n_x3

            %% convert initial condition to weights
            Phi0        = gp.splinebasis(x1vec, 0);     % zeroth derivative (basis splines) on grid
            Phi0_inv    = full(inv(Phi0));
            U0_weights  = permute(U0, [2 1 3 4]);           % n_x1,3,n_x2,n_x3
            U0_weights  = pagemtimes(Phi0_inv, U0_weights); % n_spline,3,n_x2,n_x3
            U0_weights  = fft(fft(U0_weights,[],4),[],3);   % n_spline,3,n_k2,n_k3
            U0_weights  = conj(U0_weights);

            %% check we recover original field
            U0_test     = gp.designMatrixProduct(U0_weights, xquery);
            U0_test     = reshape(U0_test, [3 size(x1m)]);
            testCase.verifyEqual(U0_test, U0, 'AbsTol', 1e-6, ...
                'Velocity field initial condition should match reference solution');

            %% compute acceleration using ChannelGP method
            a_test      = gp.acceleration(xquery, U0_weights);
            a_test      = reshape(a_test, [3 size(x1m)]); % 3,n_x1,n_x2,n_x3

            %% compare to reference solution
            testCase.verifyEqual(a_test, a_ref, 'AbsTol', 2e-3, ...
                'Acceleration field should match reference solution for Taylor-Green vortex initial condition');
            return;
            %% debug plot
            disp(max(abs(a_test(:)-a_ref(:))));
            figure(1);
            clf;
            plot(a_ref(:), a_test(:), '.')
            %plot3(xquery(2,:), xquery(3,:), a_ref(2,:), '.')
            %hold on
            %plot3(xquery(2,:), xquery(3,:), a_test(2,:), 'o')
        end

        function testCovarianceTensor(testCase)
            % testCovarianceTensor
            % Test the covarianceTensor method of ChannelGP class
            % by comparing its output to a manually computed covariance
            % at grid points corresponding to channelGP.x1vec, channelGP.r2vec, channelGP.r3vec

            %% Create (subset of) grid points of the ChannelGP object
            x1vec   = testCase.gpmodel.x1vec(1:2:end);
            r2vec   = ifftshift(testCase.gpmodel.r2vec); % shift so that 0 is at the start
            r3vec   = ifftshift(testCase.gpmodel.r3vec); % shift so that 0 is at the start
            n_x1    = length(x1vec);
            n_x2    = length(r2vec);
            n_x3    = length(r3vec);
            [x1m,x2m,x3m] = ndgrid(x1vec, r2vec, r3vec);
            xP      = [1;0;0]*x1vec; % just evaluate at a single line of points
            xQ      = [x1m(:) x2m(:) x3m(:)]';
            P       = size(xP,2);
            Q       = size(xQ,2);

            %% Evaluate covariance using covarianceTensor method
            R_test = testCase.gpmodel.covarianceTensor(xP, xQ, 'Matrix', false);
            % R_test is size (3,P,3,Q) = (3,n_x1,3,n_x1*n_x2*n_x3)
            % reshape to (3,n_x1,3,n_x1,n_x2,n_x3)
            R_test = reshape(R_test, [3 n_x1 3 n_x1 n_x2 n_x3]);

            %% Manually compute covariance at these points
            kernel = testCase.gpmodel.kernel(); % (3*n_spline,3*n_spline,n_k2,n_k3)
            % evaluate spline basis at x1vec
            Phi1_p  = testCase.gpmodel.splinebasis(x1vec,0); % (n_x1,n_spline)
            Phi1_p  = full(blkdiag(Phi1_p,Phi1_p,Phi1_p)); % (3*n_x1,3*n_spline)
            kernel  = pagemtimes(Phi1_p, pagemtimes(kernel, Phi1_p')); % (3*n_x1,3*n_x1,n_k2,n_k3)
            % transform to physical space
            R_phys  = ifft(ifft(kernel,[],4),[],3,'symmetric'); % (3*n_x1,3*n_x1,n_k2,n_k3)
            R_phys  = reshape(R_phys, [n_x1 3 n_x1 3 n_x2 n_x3]);
            R_phys  = permute(R_phys, [2 1 4 3 5 6]); % (3,n_x1,3,n_x1,n_x2,n_x3)
            % flip ordering (i.e sign) in r2 and r3 directions to be 
            % consistent with the definition of r = xP - xQ
            R_phys  = R_phys(:,:,:,:,[1 end:-1:2],[1 end:-1:2]);

            %% check they match
            testCase.verifyEqual(R_test, R_phys, 'AbsTol', 1e-9, ...
                'Covariance tensors should match at grid points');
        end

        function testPositiveDefinite(testCase, Approximate)
            % test that the kernel returned by covarianceTensor
            % is positive definite for a set of random points
            %% generate random points in the domain
            P = 100; % number of random points to test
            domain_lim = testCase.gpmodel.domain_lim;
            domain_size= domain_lim(2,:) - domain_lim(1,:);
            xP = diag(domain_size) * rand(3,P) + domain_lim(1,:)';
            %% evaluate covariance
            R = testCase.gpmodel.covarianceTensor(xP, xP, 'Approximate', Approximate, 'Matrix', true);
            %% check for Hermitian symmetry
            testCase.verifyEqual(R, R', 'AbsTol', norm(R)*1e-9, ...
                'Covariance matrix should be Hermitian symmetric');
            %% check that it is positive definite
            R = 0.5 * (R + R'); % ensure Hermitian symmetry exactly
            lambda = eig(R);
            testCase.verifyGreaterThanOrEqual(min(real(lambda)), -1e-10, ...
                'Covariance matrix should be positive semi-definite');
        end

        function testCovarianceTensorApproximate(testCase)
            % testCovarianceTensorApproximate
            % Test the covarianceTensorApproximate method of ChannelGP class
            % by comparing its output to the covarianceTensor method
            % for a set of random points.

            %% generate random points in the domain
            % size of random points chosen
            P = 100;
            % get domain
            domain_lim = testCase.gpmodel.domain_lim;
            domain_size= domain_lim(2,:) - domain_lim(1,:);
            % generate random points in the domain
            xP = diag(domain_size) * rand(3,P) + domain_lim(1,:)';

            %% evaluate covariance using approximate method
            R_approx = testCase.gpmodel.covarianceTensor(xP, xP, 'Approximate', true, 'Matrix', true);

            %% evaluate covariance using exact method
            R_exact  = testCase.gpmodel.covarianceTensor(xP, xP, 'Approximate', false, 'Matrix', true);

            %% compare the maximum absolute difference
            testCase.verifyEqual(R_approx, R_exact, 'AbsTol', 1e-2*norm(R_exact), ...
                'Covariance tensors from approximate and exact methods should match closely');
        end

        function testGenerateEnsemble(testCase)
            % testGenerateEnsemble
            % Test the generateEnsemble method of ChannelGP class
            % generate a set of flow realisations for no input data points
            % this should correspond to sampling from the prior
            % then verify that the ensemble mean and covariance
            % match the model mean and covariance
            return;% disable this test
            n_k2    = testCase.gpmodel.n_k2;
            n_k3    = testCase.gpmodel.n_k3;
            n_spline= testCase.gpmodel.n_basis(1);
            n_paths = 1000; % number of realisations to generate
            n_repeat= 1;

            K_avg   = 0;
            for i = 1 : n_repeat
                ensemble = testCase.gpmodel.generateEnsemble([], [], n_paths, [], []);
                % compute covariance
                weights = ensemble.weights - ensemble.meanWeights; % (n_spline,3,n_k2,n_k3,n_paths)
                weights = reshape(weights, [n_spline*3,1,n_k2,n_k3,n_paths]);
                weights = permute(weights, [1 5 3 4 2]); % (n_spline*3,n_paths,n_k2,n_k3,1)
                K_samp  = pagemtimes(weights, 'none', weights, 'ctranspose'); % (n_spline*3,n_spline*3,n_k2,n_k3)
                K_samp  = K_samp / n_paths;
                K_avg   = K_avg + K_samp / n_repeat;
            end

            % compare to model covariance
            K_model = testCase.gpmodel.kernel(); % (n_spline*3,n_spline*3,n_k2,n_k3)

            %testCase.verifyEqual(K_avg, K_model, 'AbsTol', rms(abs(K_model(:))) * 1e-2, ...
            %    'Ensemble covariance should match model covariance');
        end


        function testSetHyperparameters(testCase)
            % testSetHyperparameters
            % Test the setHyperparameters method of ChannelGP class
            % by assigning a random positive definite covariance tensor
            % and a random mean flow field, and verifying that the internal
            % state of the ChannelGP object is updated correctly.
            % 
            % this test should be run last because it modifies the setup of
            % testCase.gpmodel, which can cause
            % testCovarianceTensorApproximate to fail

            %% define sizes
            n_x1    = testCase.gpmodel.n_x(1); %#ok<*PROP>
            n_k2    = testCase.gpmodel.n_k2;
            n_k3    = testCase.gpmodel.n_k3;

            %% Create random mean flow field
            U_mean = randn(3, n_x1);
            
            %% Generate random positive definite correlation tensor
            % create positive definite Fourier/Spline coefficients
            R_four  = randn(3*n_x1, 3*n_x1, n_k2, n_k3) ... 
                    + 1i * randn(3*n_x1, 3*n_x1, n_k2, n_k3);
            R_four  = pagemtimes(R_four, 'none', R_four, 'ctranspose');
            % ensure it corresponds to a real-valued field
            ik2pair = [1 n_k2:-1:2];
            ik3pair = [1 n_k3:-1:2];
            R_four  = 0.5*(R_four + conj(R_four(:,:,ik2pair,ik3pair)));
            % compute cholesky facotr
            choleskyFactor=zeros(3*n_x1,3*n_x1,n_k2,n_k3);
            for ik2 = 1 : n_k2
                for ik3 = 1 : n_k3
                    [L,p] = chol(R_four(:,:,ik2,ik3),'lower');
                    choleskyFactor(:,:,ik2,ik3) = L;
                end
            end
            R_four  = pagemtimes(choleskyFactor, 'none', choleskyFactor, 'ctranspose');
            % transform from spline coefficients to grid
            x1vec   = testCase.gpmodel.x1vec;
            Phi1    = testCase.gpmodel.splinebasis(x1vec,0);
            Phi1    = full(blkdiag(Phi1,Phi1,Phi1));
            R_four  = pagemtimes(Phi1, pagemtimes(R_four, Phi1'));
            % Transform to physical space
            R_phys = ifft(ifft(R_four, [], 3), [], 4,'symmetric');
            % shift origin to coincide with channelGP.r2vec==0, channelGP.r3vec==0
            R_phys = fftshift(fftshift(R_phys, 3), 4);
            % reorder and reshape to n_x1,n_x1,n_k2,n_k3,3,3
            R_phys = reshape(R_phys, [n_x1 3 n_x1 3 n_k2 n_k3]);
            R_phys = permute(R_phys, [1 3 5 6 2 4]);
            
            %% Call setHyperparameters
            testCase.gpmodel.setHyperparameters(R_phys, U_mean);
            
            %% Verify that Cholesky factor matches expected
            testCase.verifyEqual(testCase.gpmodel.kernelFactor, choleskyFactor, 'AbsTol', 1e-10, ...
                'Cholesky factor should match the one computed from R_phys');

            %% Verify that mean flow returns same values on input grid
            U_returned = testCase.gpmodel.meanFlow([1;0;0] * testCase.gpmodel.x1vec);
            testCase.verifyEqual(U_returned, U_mean, 'AbsTol', 1e-12, ...
                'Mean flow should match the input mean flow field');
        end
    end
end