classdef IsotropicGPTest < matlab.unittest.TestCase
    properties
        gpmodel
        pool % parallel pool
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
            kappa   = 0:kmax;
            n_kappa = numel(kappa);
            n_r     = 8*kmax;
            % radial points to sample correlation function, corresponds to box size of 2pi
            r_vec   = linspace(0, 2*pi*sqrt(3), n_r); 

            %% create parallel pool
            testCase.pool = gcp('nocreate');
            if isempty(testCase.pool)
                testCase.pool = parpool('Threads');
            end
            
            %% Initialize gpmodel
            testCase.gpmodel = IsotropicGP(r_vec, tau, kappa);
            % random positive kernel hyperparameters
            delta = zeros(n_kappa,1);
            delta(1)=1;
            delta(2)=2;
            testCase.gpmodel.theta_U = delta;% randn(n_kappa,1).^2;
            % manually set RLL and RNN
            [RLL,RNN] = testCase.gpmodel.correlation(r_vec, 0, 'Approximate', false);
            testCase.gpmodel.RLL = RLL;
            testCase.gpmodel.RNN = RNN;
        end

        function teardown(testCase)
            % delete parallel pool
            if ~isempty(testCase.pool)
                delete(testCase.pool);
            end
        end
    end
    
    methods (Test)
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