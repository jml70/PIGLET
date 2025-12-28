classdef IsotropicGPTest < matlab.unittest.TestCase
    properties
        gpmodel
    end

    properties (TestParameter)
        Approximate = {false, true};
        KernelType = {'gaussian'};
    end
    
    methods (TestClassSetup)
        function setup(testCase)
            %% Initialize model
            tau     = 0; % single time
            kmax    = 32;
            kappa   = 1:kmax;
            n_kappa = numel(kappa);
            n_r     = 8*kmax;
            % radial points to sample correlation function, corresponds to box size of 2pi
            r_vec   = linspace(0, 2*pi*sqrt(3), n_r); 
            
            %% Initialize gpmodel
            testCase.gpmodel = IsotropicGP(r_vec, tau, kappa);
            % random positive kernel hyperparameters
            testCase.gpmodel.theta_U = abs(randn(n_kappa,1));
            % manually set RLL and RNN
            [RLL,RNN] = testCase.gpmodel.correlation(r_vec, 0, 'Approximate', false);
            testCase.gpmodel.RLL = RLL;
            testCase.gpmodel.RNN = RNN;
        end
    end
    
    methods (Test)
        function testKernelGradient(testCase, KernelType)
            % testKernelGradient
            % Test the gradient of the kernelBasis method
            % by comparing finite difference gradients to analytical gradients
            gpmodel         = testCase.gpmodel;
            gpmodel.kernelType = KernelType; % set the kernel type for the gpmodel
            r               = logspace(-3, 0, 1e5) * gpmodel.r_edges(end)/2;
            [RLL,RNN]       =gpmodel.correlation(r, 'Derivative', 0, 'Approximate', false);
            [RLL_d1,RNN_d1] =gpmodel.correlation(r, 'Derivative', 1, 'Approximate', false);
            [RLL_d2,RNN_d2] =gpmodel.correlation(r, 'Derivative', 2, 'Approximate', false);

            %% compare to finite difference gradient
            RLL_fd1 = gradient(RLL, r);
            RNN_fd1 = gradient(RNN, r);
            RLL_fd2 = gradient(RLL_d1, r);
            RNN_fd2 = gradient(RNN_d1, r);

            %% compare the gradients
            testCase.verifyEqual(RLL_d1, RLL_fd1, 'RelTol', 1e-3, ...
                'First derivative of longitudinal correlation function does not match finite difference');
            testCase.verifyEqual(RNN_d1, RNN_fd1, 'RelTol', 1e-3, ...
                'First derivative of transverse correlation function does not match finite difference');
            testCase.verifyEqual(RLL_d2, RLL_fd2, 'RelTol', 1e-2, ...
                'Second derivative of longitudinal correlation function does not match finite difference');
            testCase.verifyEqual(RNN_d2, RNN_fd2, 'RelTol', 1e-2, ...
                'Second derivative of transverse correlation function does not match finite difference');
        end

        function testPositiveDefinite(testCase, Approximate, KernelType)
            % test that the kernel returned by covarianceTensor
            % is positive definite for a set of random points
            %% generate random set of points
            P           = 50;
            % get size of domain
            box_size    = testCase.gpmodel.r_edges(end) / sqrt(3);
            % generate random points in the domain
            xP          = box_size * rand(3,P);

            %% override kernel type
            testCase.gpmodel.kernelType = KernelType; % set the kernel type for the gpmodel
            % manually set RLL and RNN
            [RLL,RNN] = testCase.gpmodel.correlation(testCase.gpmodel.r_edges, 0, 'Approximate', false);
            testCase.gpmodel.RLL = RLL;
            testCase.gpmodel.RNN = RNN;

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

        function testEnergySpectralDensity(testCase)
            % testEnergySpectralDensity
            % Test the energySpectralDensity method of IsotropicGP
            % by comparing the kinetic energy obtained from the
            % spectral density to the kinetic energy obtained
            % from the single-point variance
            gpmodel = testCase.gpmodel;
            
            %% evaluate energy spectral density at a range of kappa values
            kappa   = linspace(0, 4*max(gpmodel.kappa), 1e5);
            E3D     = gpmodel.energySpectralDensity(kappa);
            % integrate to get kinetic energy
            tke     = trapz(kappa, E3D); % should be 3/2 * (u1^2 + u2^2 + u3^2)

            %% evaluate single-point variance
            uvar    = gpmodel.variance([0;0;0]); % should be [u1^2;u2^2;u3^2]
            tke_ref = sum(uvar)/2;

            %% compare the two solutions
            testCase.verifyEqual(tke, tke_ref, 'AbsTol', 1e-6*norm(tke_ref), ...
                'Kinetic energy from spectral density should match kinetic energy from single-point variance');
        end

        function testCovarianceTensorApproximate(testCase, KernelType)
            % testCovarianceTensorApproximate
            % Test the covarianceTensorApproximate method of gpmodel class
            % by comparing its output to the covarianceTensor method
            % for a set of random points.

            %% generate random points in the domain
            % size of random points chosen
            P = 50;
            % get size of domain
            box_size    = testCase.gpmodel.r_edges(end) / sqrt(3);
            % generate random points in the domain
            xP          = box_size * rand(3,P);

            %% override kernel type
            testCase.gpmodel.kernelType = KernelType; % set the kernel type for the gpmodel
            % manually set RLL and RNN
            [RLL,RNN] = testCase.gpmodel.correlation(testCase.gpmodel.r_edges, 0, 'Approximate', false);
            testCase.gpmodel.RLL = RLL;
            testCase.gpmodel.RNN = RNN;

            %% evaluate covariance using approximate method
            R_approx  = testCase.gpmodel.covarianceTensor(xP, xP, 'Approximate', true, 'Matrix', true);

            %% evaluate covariance using exact method
            R_exact  = testCase.gpmodel.covarianceTensor(xP, xP, 'Approximate', false, 'Matrix', true);

            %% compare the maximum absolute difference
            testCase.verifyEqual(R_approx, R_exact, 'AbsTol', 1e-2*norm(R_exact), ...
                'Covariance tensors from approximate and exact methods should match closely');
        end
    end
end