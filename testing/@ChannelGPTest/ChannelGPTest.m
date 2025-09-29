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
    end
    
    methods (TestClassSetup)
        function setup(testCase)
            %% Initialize grid
            % Define grid sizes
            testCase.n_x1 = 17;
            testCase.n_x2 = 17;
            testCase.n_x3 = 9;
            testCase.tau = 0;
            % Define grid
            testCase.x1 = linspace(-1, 0, testCase.n_x1);
            testCase.x2 = linspace(0, pi/3, testCase.n_x2);
            testCase.x3 = linspace(0, pi/6, testCase.n_x3);
            
            %% Initialize ChannelGP
            testCase.gpmodel = ChannelGP(testCase.x1, testCase.x2, testCase.x3, [], testCase.tau);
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
            kernelFactor = tril(ones(3*n_spline)) .* kernelFactor; % make lower triangular
            for i = 1 : n_spline
                kernelFactor(i,i,:,:) = abs(kernelFactor(i,i,:,:)); % ensure positive definiteness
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
            P = 50;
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