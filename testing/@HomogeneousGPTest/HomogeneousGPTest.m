classdef HomogeneousGPTest < matlab.unittest.TestCase
    % HomogeneousGPTest   Test case for HomogeneousGP class
    properties
        gpmodel
    end

    methods (TestClassSetup)
        function setup(testCase)
            %% Initialize model
            N     = [16,16,16];
            x1vec = (0:N(1)-1) / N(1) * 2*pi;
            x2vec = (0:N(2)-1) / N(2) * 2*pi;
            x3vec = (0:N(3)-1) / N(3) * 2*pi;
            testCase.gpmodel = HomogeneousGP(x1vec, x2vec, x3vec);
            
            %% generate random kernel hyperparameters
            kernelFactor = randn([3 3 N]) + 1i*randn([3 3 N]);
            kernelFactor(:,:,1,1,1) = 0; % zero mode has zero energy
            flip1 = [1 N(1):-1:2];
            flip2 = [1 N(2):-1:2];
            flip3 = [1 N(3):-1:2];
            % factorisation must correspond to real-valued kernel
            kernelFactor = 1/2 * (kernelFactor + conj(kernelFactor(:,:,flip1,flip2,flip3)));
            testCase.gpmodel.kernelFactor = kernelFactor;
        end
    end

    methods (Test)
        function testConstructor(testCase)
            % testConstructor   Test the constructor of HomogeneousGP
            gp    = testCase.gpmodel;
            N     = gp.n_x;
            Nodd  = N + mod(N+1,2);
            x1vec = (0:N(1)-1) / N(1) * 2*pi;
            x2vec = (0:N(2)-1) / N(2) * 2*pi;
            x3vec = (0:N(3)-1) / N(3) * 2*pi;
            gp = HomogeneousGP(x1vec, x2vec, x3vec);
            testCase.verifyEqual(gp.x1vec, x1vec);
            testCase.verifyEqual(gp.x2vec, x2vec);
            testCase.verifyEqual(gp.x3vec, x3vec);
            testCase.verifyEqual(gp.domainSize, [2*pi, 2*pi, 2*pi],'AbsTol',1e-10);
            testCase.verifyEqual(gp.domain, [0,0,0;2*pi,2*pi,2*pi],'AbsTol',1e-10);
            testCase.verifyNotEmpty(gp.k1vec);
            testCase.verifyNotEmpty(gp.k2vec);
            testCase.verifyNotEmpty(gp.k3vec);
            testCase.verifySize(gp.R00, [3,3]);
            testCase.verifySize(gp.kernelFactor, [3,3,N]);
            %testCase.verifySize(gp.meanWeights, [3*prod(Nodd),1]);
        end

        function testToVectorWeights(testCase)
            % testToRealWeights
            % test that toTensorWeights and toVectorWeights are inverses

            %% create random tensor weights
            gp      = testCase.gpmodel;
            T       = 5; % number of repeats
            w_four  =    randn(3,T,gp.n_x(1),gp.n_x(2),gp.n_x(3)) ...
                    + 1i*randn(3,T,gp.n_x(1),gp.n_x(2),gp.n_x(3)); % 3,T,n1,n2,n3
            % ensure conjugate symmetry
            flip1   = [1 gp.n_x(1):-1:2];
            flip2   = [1 gp.n_x(2):-1:2];
            flip3   = [1 gp.n_x(3):-1:2];
            w_four = 1/2 * (w_four + conj(w_four(:,:,flip1,flip2,flip3)));
            
            %% convert to vector weights and back
            w_vec = gp.toVectorWeights(w_four);
            w_four_test = gp.toTensorWeights(w_vec);

            %% verifty size
            n_odd = gp.n_x + mod(gp.n_x+1,2);
            %testCase.verifySize(w_vec, [3*prod(n_odd), T]);
            testCase.verifySize(w_four_test, size(w_four));

            %% verify equality
            testCase.verifyEqual(w_four_test, w_four, 'AbsTol', 1e-10);
        end

        function testDesignMatrixProduct(testCase)
            % testDesignMatrixProduct
            % test that designMatrixProduct is consistent with
            % inverse FFT computation

            %% create random weights
            gp      = testCase.gpmodel;
            % random field in physical space
            u_phys  = randn(3, 1, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,1,n1,n2,n3
            % find fourier transform
            u_four  = fft(fft(fft(u_phys,[],5),[],4),[],3);
            % query points correspond to cartesian grid
            [x1m,x2m,x3m] = ndgrid(gp.x1vec, gp.x2vec, gp.x3vec);
            query   = [x1m(:)'; x2m(:)'; x3m(:)']; % 3,P
            P       = size(query,2); 

            %% evaluate process at grid points from weights
            u_test  = gp.designMatrixProduct(u_four, query);
            u_phys  = reshape(u_phys, [3, P]);

            testCase.verifyEqual(u_test, u_phys, 'AbsTol', 10*gp.nufft_tolerance);
        end

        function testCovarianceInnerProduct(testCase)
            % testCovarianceInnerProduct
            % Test the covarianceInnerProduct method of HomogeneousGP
            % by comparing its output to direct evaluation of the covariance

            %% choose points on the grid
            gp  = testCase.gpmodel;
            P   = 50;
            Q   = 75;
            T   = 1; % number of realisations
            xP  = diag(gp.domainSize) * rand(3,P);
            xQ  = diag(gp.domainSize) * rand(3,Q);
            % random target at these points
            wQ  = randn(3,Q,T);
            
            %% evaluate covariance inner product directly
            R               = gp.covarianceTensor(xP, xQ, 'Matrix', true); % 3*P,3*Q
            wQmat           = reshape(wQ, 3*Q, T);
            R_dot_w_exact   = reshape(R * wQmat, [3,P,T]); % 3,P,T

            %% evaluate covariance inner product using method
            [R_dot_w_test, weights] = gp.covarianceInnerProduct(xP, xQ, wQ);
            testCase.verifyEqual(R_dot_w_test, R_dot_w_exact, 'AbsTol', 10*gp.nufft_tolerance);

            %% verify that weights can be used to reproduce R_dot_w_test
            R_dot_w_from_weights = gp.designMatrixProduct(weights, xP);
            testCase.verifyEqual(R_dot_w_from_weights, R_dot_w_exact, 'AbsTol', 10*gp.nufft_tolerance);
        end

        function testCovarianceTensor(testCase)
            % testCovarianceTensor
            % Test the covarianceTensor method of HomogeneousGP
            % is consistent with the definition of the covariance 
            % from the energy spectral density

            %% choose points on the grid
            gp  = testCase.gpmodel;
            [r1m,r2m,r3m] = ndgrid(gp.x1vec, gp.x2vec, gp.x3vec);
            xP  = [r1m(:)'; r2m(:)'; r3m(:)'];
            P   = size(xP,2);
            xQ  = [0;0;0]; % single point at origin
            Q   = size(xQ,2);

            %% evaluate the covariance tensor at these points
            R   = gp.covarianceTensor(xP, xQ, 'Matrix', false); % 3,P,3,1
            testCase.verifySize(R, [3,P,3,Q]);

            %% compute Inverse FFT of the kernel factor
            kernel = gp.kernel(); % 3,3,n1,n2,n3
            R_exact= ifft(ifft(ifft(kernel,[],5),[],4),[],3,'symmetric'); % 3,3,n1,n2,n3
            R_exact= permute(R_exact, [1 3 4 5 2]); % 3,n1,n2,n3,3
            R_exact= reshape(R_exact, [3,P,3]); % 3,P,3

            %% compare to covarianceTensor output
            testCase.verifyEqual(R, R_exact, 'AbsTol', 100*gp.nufft_tolerance);
        end

        function testVariance(testCase)
            % testVariance   Test the updateVariance method of HomogeneousGP
            gp = testCase.gpmodel;
            gp.updateVariance();
            R  = gp.covarianceTensor([0;0;0], [0;0;0], 'Matrix', true); % 3,3
            testCase.verifyEqual(gp.R00, R, 'AbsTol', 1e-7);
        end

        function testPositiveDefinite(testCase)
            % testPositiveDefinite   
            % Test the covarianceTensor method of HomogeneousGP
            % returns a positive definite matrix for a set of random points

            %% create a set of random points within the domain
            gp  = testCase.gpmodel;
            P   = 50;
            xP  = diag(gp.domainSize) * rand(3,P);

            %% evaluate the covariance tensor at these points
            R   = gp.covarianceTensor(xP, xP, 'Matrix', true);
            testCase.verifySize(R, [3*P, 3*P]);
            
            %% check symmetry
            testCase.verifyEqual(R, R', 'AbsTol', 10*gp.nufft_tolerance);

            %% check positive definiteness
            R     = 1/2*(R+R');
            [~,p] = chol(R);
            testCase.verifyEqual(p, 0, 'Covariance matrix is not positive definite');
        end
    end
end