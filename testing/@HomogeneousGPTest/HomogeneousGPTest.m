classdef HomogeneousGPTest < matlab.unittest.TestCase
    % HomogeneousGPTest   Test case for HomogeneousGP class
    properties
        gpmodel
    end

    properties (TestParameter)
        Orientation = {1, 2, 3};
    end

    methods (TestClassSetup)
        function setup(testCase)
            %% Initialize model
            N     = [8,8,8];
            x1vec = (0:N(1)-1) / N(1) * 2*pi;
            x2vec = (0:N(2)-1) / N(2) * 2*pi;
            x3vec = (0:N(3)-1) / N(3) * 2*pi;
            testCase.gpmodel = HomogeneousGP(x1vec, x2vec, x3vec);
            testCase.gpmodel.nu = 1;
            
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
        function testAccelerationGradient(testCase)
            % testAccelerationGradient
            % test the gradient output of the accelerationField method
            % using a random velocity field
            % and a random test function
            gp          = testCase.gpmodel;
            gp.nu=0;
            T           = 1; % number of realisations
            u_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            u_four      = fft(fft(fft(u_phys,[],5),[],4),[],3); % fourier transform
            
            % create random test function
            t_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            t_four      = fft(fft(fft(t_phys,[],5),[],4),[],3); % fourier transform
            [a_four, gradphi] = gp.accelerationField(u_four, t_four); % compute acceleration field and gradient
            phi0        = sum(a_four .* conj(t_four), [1 3 4 5]); % compute phi

            % finite difference check
            delta       = 1e-3 * rms(u_phys(:));
            sz          = numel(u_four);
            gradphi_fd   = zeros(size(gradphi));
            for i = 1 : sz
                % perturb velocity field in physical spce
                u_four_plus = u_four;
                u_four_plus(i) = u_four_plus(i) + delta;%
                a_four_plus = gp.accelerationField(u_four_plus);
                phi_plus    = sum(a_four_plus .* conj(t_four), [1 3 4 5]);
                % finite difference approximation to gradient
                gradphi_fd(i) = (phi_plus - phi0) / delta;
            end
            %gradphi_fd = ifft(ifft(ifft(gradphi_fd,[],5),[],4),[],3);

            % compare gradients
            % figure(1000);
            % clf;
            % plot(real(gradphi_fd(:)), real(gradphi(:)), '.');
            % hold on;
            % plot(imag(gradphi_fd(:)), imag(gradphi(:)), '.');

            testCase.verifyEqual(gradphi, gradphi_fd, 'AbsTol', 1e-5*rms(gradphi_fd(:)), ...
                'Gradient from accelerationField does not match finite difference approximation');
        end

        function testAccelerationField3D(testCase, Orientation)
            % testAccelerationField3D
            % test the accelerationField method of ChannelGP class
            % using a 3D Taylor-Green vortex initial condition

            %% define grid
            gp          = testCase.gpmodel;
            x1vec       = gp.x1vec;
            x2vec       = gp.x2vec; % shift so that 0 is at the start
            x3vec       = gp.x3vec; % shift so that 0 is at the start
            [x1m,x2m,x3m] = ndgrid(x1vec, x2vec, x3vec);
            xquery      = [x1m(:)'; x2m(:)'; x3m(:)']; % 3, n_x1*n_x2*n_x3

            %% Define Taylor green vortex initial condition
            kappa      = 2*pi./gp.domainSize; % wavenumbers in each direction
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
            U0_weights  = fft(fft(fft(U0,[],4),[],3),[],2); % (3,n1,n2,n3)
            U0_weights  = permute(U0_weights, [1 5 2 3 4]); % (3,1,n1,n2,n3)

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
            testCase.verifyEqual(a_test, a_ref, 'AbsTol', 1e-6*rms(a_ref(:)), ...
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
            testCase.verifyEqual(R_dot_w_test, R_dot_w_exact, 'AbsTol', 100*gp.nufft_tolerance);

            %% verify that weights can be used to reproduce R_dot_w_test
            R_dot_w_from_weights = gp.designMatrixProduct(weights, xP);
            testCase.verifyEqual(R_dot_w_from_weights, R_dot_w_exact, 'AbsTol', 100*gp.nufft_tolerance);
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