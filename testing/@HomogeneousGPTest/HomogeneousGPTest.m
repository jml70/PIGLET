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
            N     = [4 4 4];
            h     = 0.2;
            x1vec = (0:N(1)-1) / N(1) * h;
            x2vec = (0:N(2)-1) / N(2) * h;
            x3vec = (0:N(3)-1) / N(3) * h;
            testCase.gpmodel = HomogeneousGP(x1vec, x2vec, x3vec);
            testCase.gpmodel.nu = 1;
            testCase.gpmodel.nufft_tolerance = 1e-9;
            testCase.gpmodel.noiseVariance = 1e-3;
            testCase.gpmodel.accNoiseVariance = 1e-3;
            
            %% generate random kernel hyperparameters
            rng(1);
            kernelFactor    = randn([3 2 N]) + 1i*randn([3 2 N]);
            kernelFactor(:,:,1,1,1) = 0; % zero mode has zero energy
            flip1           = [1 N(1):-1:2];
            flip2           = [1 N(2):-1:2];
            flip3           = [1 N(3):-1:2];
            % zero out Nyquist frequency mode
            kernelFactor(:,:,N(1)/2+1,:,:)=0;
            kernelFactor(:,:,:,N(2)/2+1,:)=0;
            kernelFactor(:,:,:,:,N(3)/2+1)=0;
            % factorisation must correspond to real-valued kernel
            kernelFactor = 1/2 * (kernelFactor + conj(kernelFactor(:,:,flip1,flip2,flip3)));
            testCase.gpmodel.kernelFactor = kernelFactor;

            % random mean flow
            meanWeights = randn([3 1 N]) + 1i*randn([3 1 N]);
            testCase.gpmodel.meanWeights = meanWeights;
        end
    end

    methods (Test)
        function testObjectiveHessian(testCase)
            % testObjectiveHessian
            % test the Hessian-vector product of the dataObjective method of the HomogeneousGP class

            % create a random velocity field and sample it at query points with noise
            rng(1);
            gp          = testCase.gpmodel;
            P           = 100; % number of query points
            pos         = diag(testCase.gpmodel.domainSize) * rand(3,P) ...
                        + testCase.gpmodel.domain(1,:)'; % 3,P
            vel         = randn(3,P); % 3,P
            weights     = randn(3*prod(gp.n_x),1); % random weights in vector format
            
            % evaluate objective and gradient at random weights
            [f,grad,Hinfo] = gp.dataObjective(weights, pos, vel);
            
            % evaluate Hessian-vector product at random vector
            dv          = 1e-2 * rms(grad(:));
            v           = dv * randn(size(weights)); % random vector to apply Hessian to
            Hv          = gp.dataObjectiveHessianProduct(Hinfo, v);

            % finite difference check
            [fp,gradp]  = gp.dataObjective(weights + v, pos, vel);
            [fm,gradm]  = gp.dataObjective(weights - v, pos, vel);
            Hv_fd       = (gradp - gradm) / (2);

            % check that Hessian-vector product matches finite difference approximation
            testCase.verifyEqual(Hv, Hv_fd, ...
                'AbsTol', 1e-2*rms(Hv_fd-v), ...
                'Hessian-vector product does not match finite difference approximation');

            %%  debug plot
            return;
            figure(1021);
            clf;
            plot(Hv_fd(:) - v, Hv(:) - v, '.');
        end

        function testDataObjective(testCase)
            % testDataObjective
            % test the dataObjective method of the HomogeneousGP class
            % 
            % create a random velocity field and sample it at query points with noise
            % then check that the gradient of the data objective matches a finite difference approximation
            rng(1);
            gp          = testCase.gpmodel;
            T           = 1; % number of realisations
            % start with white noise 
            u_weights   = randn(2*prod(gp.n_x), 1);
            u_four      = gp.toTensorWeights(u_weights, 'Normalised', true);

            %% create a random set of points P and sample the velocity field at these points with noise
            P           = prod(gp.n_x)/2;
            query       = diag(gp.domainSize) * rand(3,P) + gp.domain(1,:)'; % 3,P
            vel         = gp.designMatrixProduct(u_four, query); % 3,P,T
            noise       = sqrt(gp.noiseVariance) * randn(size(vel)); % 3,P,T
            vel_noisy   = vel + noise; % 3,P,T

            acc         = gp.acceleration(query, u_four); % 3,P,T
            acc_noise   = sqrt(gp.accNoiseVariance) * randn(size(acc)); % 3,P,T
            acc_noisy   = acc + acc_noise; % 3,P,T
            vel_mean    = gp.designMatrixProduct(gp.meanWeights, query);
            yvec        = vel_noisy(:) - vel_mean(:);
            
            %% find the optimal solution using GPR
            K_yy        = gp.inputKernel(query);
            event_white = K_yy \ yvec(:);
            [~,weights0]= gp.covarianceInnerProduct(query, query, reshape(event_white,3,[]), 'Approximate', false);
            weights0    = weights0 + gp.meanWeights;

            %% check that objective is zero at weights= and noise = 0
            f_zero      = gp.dataObjective(zeros(2*prod(gp.n_x),1), query, vel_mean);
            testCase.verifyEqual(f_zero, 0, 'AbsTol', 1e-10, 'Objective should be zero at zero weights and zero noise');

            %% check gradient is zero at optimal solution
            % solve for whitened weights in minimum norm sense for weights
            weights0_vec= gp.toVectorWeights(weights0, 'Normalised', true);
            % check: does forward definition agree?
            weights0_check = gp.toTensorWeights(weights0_vec, 'Normalised', true); 
            disp(norm(weights0 - weights0_check, 'fro'))

            [f0,grad0]  = gp.dataObjective(weights0_vec, query, vel_noisy);
            testCase.verifyEqual(grad0, zeros(size(grad0)), 'AbsTol', 5e-3, ...
                'Gradient from dataObjective is not zero at optimum solution');

            %% evaluate data objective and gradient
            weightvec   = gp.toVectorWeights(u_four, 'Normalised', true); % convert to vector format
            [f, grad]   = gp.dataObjective(weightvec, query, vel_noisy, acc_noisy);

            %% finite difference check
            delta       = 1e-7 * rms(weightvec(:));
            grad_fd     = zeros(size(grad));
            sz          = numel(weightvec);
            for i = 1 : sz
                weightvec_plus = weightvec;
                weightvec_plus(i) = weightvec(i) + delta;
                f_plus = gp.dataObjective(weightvec_plus, query, vel_noisy, acc_noisy);
                weightvec_plus(i) = weightvec(i) - delta;
                f_minus= gp.dataObjective(weightvec_plus, query, vel_noisy, acc_noisy);
                grad_fd(i) = (f_plus - f_minus) / (2*delta);
            end

            %% compare gradients
            testCase.verifyEqual(grad, grad_fd, 'AbsTol', 1e-5*rms(grad_fd(:)), ...
                'Gradient from dataObjective does not match finite difference approximation');

            %% debug plot
            %return;
            figure(1010);
            clf;
            plot(grad_fd(:), grad(:), '.');
        end

        function testDesignMatrixGradient(testCase)
            % testDesignMatrixGradient
            % test the designMatrixProduct and designMatrixTranspose methods of the HomogeneousGP class
            % for a random set of query points and random weights
            %   u(x) = Phi(x)*w
            % we define a test function
            %   phi = u(:)' * t_at_X(:) = 
            % and compute the gradient with respect to the weights
            %   dphi/dw = Phi(x)'*t_at_X

            gp          = testCase.gpmodel;
            T           = 1; % number of realisations
            u_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            u_four      = fft(fft(fft(u_phys,[],5),[],4),[],3); % fourier transform

            %% create a random set of points P and a random test function at these points
            P           = 10;
            query       = diag(gp.domainSize) * rand(3,P) + gp.domain(1,:)'; % 3,P
            t_at_X      = randn(3, P, T); % 3,P,T
            
            %% evaluate u at query points
            u_at_X      = gp.designMatrixProduct(u_four, query); % 3,P,T
            phi         = sum(u_at_X .* t_at_X, 'all'); % compute phi

            %% compute gradient using designMatrixTranspose
            gradphi_four= gp.designMatrixTranspose(query, t_at_X); % 3,1,n1,n2,n3
            gradphi_phys= ifft(ifft(ifft(gradphi_four,[],5),[],4),[],3); % 3,1,n1,n2,n3
            %gradphi_phys= real(gradphi_phys);

            %% finite difference check
            delta       = 1e-3 * rms(u_phys(:));
            sz          = numel(u_four);
            gradphi_fd  = zeros(size(gradphi_phys));
            for i = 1 : sz
                % perturbation in physical space
                u_phys_plus = u_phys;
                u_phys_plus(i) = u_phys_plus(i) + delta;
                u_four_plus = fft(fft(fft(u_phys_plus,[],5),[],4),[],3); % fourier transform
                u_at_X_plus = gp.designMatrixProduct(u_four_plus, query); % 3,P,T
                phi_plus    = sum(u_at_X_plus .* t_at_X, 'all');
                % finite difference approximation to gradient
                gradphi_fd(i) = (phi_plus - phi) / delta;
            end
            % convert back to Fourier space
            gradphi_fd = ifft(ifft(ifft(gradphi_fd, [], 5), [], 4), [], 3);
            gradphi_fd = conj(gradphi_fd);

            %% compare gradients
            testCase.verifyEqual(gradphi_four, gradphi_fd, 'AbsTol', 1e-5*rms(gradphi_fd(:)), ...
                'Gradient from designMatrixTranspose does not match finite difference approximation');

            %% debug plot
            return;
            figure(1002);
            clf;
            plot(real(gradphi_fd(:)), real(gradphi_four(:)), '.');
            hold on;
            plot(imag(gradphi_fd(:)), imag(gradphi_four(:)), '.');
        end

        function testAccelerationGradient(testCase)
            % testAccelerationGradient
            % test the gradient output of the acceleration method
            % using a random velocity field
            % and a random test function

            gp          = testCase.gpmodel;
            T           = 1; % number of realisations
            u_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            u_four      = fft(fft(fft(u_phys,[],5),[],4),[],3); % fourier transform

            % create a random set of points P and a random test function at these points
            P           = 10;
            query       = diag(gp.domainSize) * rand(3,P) + gp.domain(1,:)'; % 3,P
            t_at_X      = randn(3, P, T); % 3,P,T

            % evaluate acceleration and gradient
            [a_at_X, gradphi_four] = gp.acceleration(query, u_four, t_at_X);
            phi0        = sum(a_at_X .* t_at_X, 'all'); % compute phi
            gradphi_phys=ifft(ifft(ifft(gradphi_four,[],5),[],4),[],3);

            % finite difference check
            delta       = 1e-4 * rms(u_phys(:));
            sz          = numel(u_four);
            gradphi_fd  = zeros(size(gradphi_four));
            for i = 1 : sz
                % perturb field in physical space
                u_phys_plus = u_phys;
                u_phys_plus(i) = u_phys_plus(i) + delta;
                u_four_plus = fft(fft(fft(u_phys_plus,[],5),[],4),[],3);
                a_at_X_plus = gp.acceleration(query, u_four_plus, t_at_X);
                phi_plus_r  = sum(a_at_X_plus .* t_at_X, 'all');
                
                % finite difference approximation to gradient
                gradphi_fd(i) = (phi_plus_r - phi0) / delta;
            end
            % convert to physical space
            gradphi_fd = ifft(ifft(ifft(gradphi_fd, [],5), [], 4), [], 3);

            %% compare gradients
            testCase.verifyEqual(gradphi_four, gradphi_fd, 'AbsTol', 1e-3*rms(gradphi_fd(:)), ...
                'Gradient from acceleration does not match finite difference approximation');

            %% debug plot
            return;
            figure(1001);
            clf;
            plot(real(gradphi_fd(:)), real(gradphi_four(:)), '.');
            hold on;
            plot(imag(gradphi_fd(:)), imag(gradphi_four(:)), '.');
        end

        function testAccelerationFieldGradient(testCase)
            % testAccelerationFieldGradient
            % test the gradient output of the accelerationField method
            % using a random velocity field
            % and a random test function
            gp          = testCase.gpmodel;
            gp.nu=1;
            T           = 1; % number of realisations
            u_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            u_four      = fft(fft(fft(u_phys,[],5),[],4),[],3); % fourier transform
            
            % create random test function
            t_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            t_four      = fft(fft(fft(t_phys,[],5),[],4),[],3); % fourier transform
            [a_four, gradphi] = gp.accelerationField(u_four, t_four); % compute acceleration field and gradient
            phi0        = sum(a_four .* conj(t_four), [1 3 4 5]); % compute phi
            % gradphi_phys= ifft(ifft(ifft(gradphi,[],5),[],4),[],3);

            % finite difference check
            delta       = 1e-3 * rms(u_phys(:));
            sz          = numel(u_four);
            gradphi_fd   = zeros(size(gradphi));
            for i = 1 : sz
                % perturbation in physical space
                u_phys_plus = u_phys;
                u_phys_plus(i) = u_phys_plus(i) + delta;
                u_four_plus = fft(fft(fft(u_phys_plus,[],5),[],4),[],3);
                a_four_plus = gp.accelerationField(u_four_plus);
                phi_plus    = sum(a_four_plus .* conj(t_four), [1 3 4 5]);
                % finite difference approximation to gradient
                gradphi_fd(i) = (phi_plus - phi0) / delta;
            end
            % convert to Fourier space
            gradphi_fd = ifft(ifft(ifft(gradphi_fd,[],5),[],4),[],3);

            %% compare gradients
            testCase.verifyEqual(gradphi, gradphi_fd, 'AbsTol', 1e-3*rms(gradphi_fd(:)), ...
                'Gradient from accelerationField does not match finite difference approximation');

            %% debug plot
            return;
            figure(1000);
            clf;
            plot(real(gradphi_fd(:)), real(gradphi(:)), '.');
            hold on;
            plot(imag(gradphi_fd(:)), imag(gradphi(:)), '.');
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

            %% compute pressure
            p_test      = gp.pressure(U0_weights, xquery);
            p_test      = reshape(p_test, size(x1m));
            
            %% compare to reference solution
            testCase.verifyEqual(a_test, a_ref, 'AbsTol', 1e-6*rms(a_ref(:)), ...
                'Acceleration field should match reference solution for Taylor-Green vortex initial condition');

            testCase.verifyEqual(p_test-p_test(1), p-p(1), 'AbsTol', 1e-6*std(p(:)), ...
                'Pressure field should match reference solution')
        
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

        function testConvectiveAccelerationGradient(testCase)
            % testAccelerationGradient
            % test the gradient output of the acceleration method
            % using a random velocity field
            % and a random test function

            gp          = testCase.gpmodel;
            T           = 1; % number of realisations
            u_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            u_four      = fft(fft(fft(u_phys,[],5),[],4),[],3); % fourier transform

            % create a random set of points P and a random test function at these points
            P           = 100;
            query       = diag(gp.domainSize) * rand(3,P) + gp.domain(1,:)'; % 3,P
            t_at_X      = randn(3, P, T); % 3,P,T

            % evaluate acceleration and gradient
            [a_at_X, gradphi_four] = gp.convectiveAcceleration(query, u_four, t_at_X);
            phi0        = sum(a_at_X .* t_at_X, 'all'); % compute phi

            % finite difference check
            delta       = 1e-4 * rms(u_phys(:));
            sz          = numel(u_four);
            gradphi_fd  = zeros(size(gradphi_four));
            for i = 1 : sz
                % perturb field in physical space
                u_phys_plus = u_phys;
                u_phys_plus(i) = u_phys_plus(i) + delta;
                u_four_plus = fft(fft(fft(u_phys_plus,[],5),[],4),[],3);
                a_at_X_plus = gp.convectiveAcceleration(query, u_four_plus, t_at_X);
                phi_plus    = sum(a_at_X_plus .* t_at_X, 'all');
                % opposite sign perturbation
                u_phys_plus = u_phys;
                u_phys_plus(i) = u_phys(i) - delta;
                u_four_plus = fft(fft(fft(u_phys_plus,[],5),[],4),[],3);
                a_at_X_plus = gp.convectiveAcceleration(query, u_four_plus, t_at_X);
                phi_minus   = sum(a_at_X_plus .* t_at_X, 'all');
                
                % finite difference approximation to gradient
                gradphi_fd(i) = (phi_plus - phi_minus) / (2*delta);
            end
            % convert to Fourier space
            gradphi_fd = ifft(ifft(ifft(gradphi_fd, [],5), [], 4), [], 3);

            %% compare gradients
            testCase.verifyEqual(gradphi_four, gradphi_fd, 'AbsTol', 1e-3*rms(gradphi_fd(:)), ...
                'Gradient from acceleration does not match finite difference approximation');

            %% debug plot
            return;
            figure(1001);
            clf;
            plot(real(gradphi_fd(:)), real(gradphi_four(:)), '.');
            hold on;
            plot(imag(gradphi_fd(:)), imag(gradphi_four(:)), '.');
        end

        function testConvectiveAccelerationFieldGradient(testCase)
            % testConvectiveAccelerationFieldGradient
            % test the gradient output of the convectiveAccelerationField method
            % using a random velocity field
            % and a random test function
            gp          = testCase.gpmodel;
            T           = 1; % number of realisations
            u_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            u_four      = fft(fft(fft(u_phys,[],5),[],4),[],3); % fourier transform
            
            % create random test function
            t_phys      = randn(3, T, gp.n_x(1), gp.n_x(2), gp.n_x(3)); % 3,T,n1,n2,n3
            t_four      = fft(fft(fft(t_phys,[],5),[],4),[],3); % fourier transform
            [a_four, gradphi] = gp.convectiveAccelerationField(u_four, t_four); % compute acceleration field and gradient
            phi0        = sum(a_four .* conj(t_four), [1 3 4 5]); % compute phi
            a_phys      = ifft(ifft(ifft(a_four,[],5),[],4),[],3);
            phi0_phys   = sum(t_phys .* a_phys, [1 3 4 5]) * prod(gp.n_x);
            % gradphi_phys= ifft(ifft(ifft(gradphi,[],5),[],4),[],3);

            % finite difference check
            delta       = 1e-6 * rms(u_phys(:));
            sz          = numel(u_four);
            gradphi_fd   = zeros(size(gradphi));
            for i = 1 : sz
                % perturbation in physical space
                u_phys_plus = u_phys;
                u_phys_plus(i) = u_phys(i) + delta;
                u_four_plus = fft(fft(fft(u_phys_plus,[],5),[],4),[],3);
                a_four_plus = gp.convectiveAccelerationField(u_four_plus);
                phi_plus    = sum(a_four_plus .* conj(t_four), [1 3 4 5]);
                % opposite sign perturbation
                u_phys_plus = u_phys;
                u_phys_plus(i) = u_phys(i) - delta;
                u_four_plus = fft(fft(fft(u_phys_plus,[],5),[],4),[],3);
                a_four_plus = gp.convectiveAccelerationField(u_four_plus);
                phi_minus   = sum(a_four_plus .* conj(t_four), [1 3 4 5]);

                % finite difference approximation to gradient
                gradphi_fd(i) = (phi_plus - phi_minus) / (2*delta);
            end
            % convert to Fourier space
            gradphi_fd = ifft(ifft(ifft(gradphi_fd,[],5),[],4),[],3);

            %% compare gradients
            testCase.verifyEqual(gradphi, gradphi_fd, 'AbsTol', 1e-6*rms(gradphi_fd(:)), ...
                'Gradient from accelerationField does not match finite difference approximation');

            %% debug plot
            return;
            figure(1000);
            clf;
            plot(real(gradphi_fd(:)), real(gradphi(:)), '.');
            hold on;
            plot(imag(gradphi_fd(:)), imag(gradphi(:)), '.');
        end

        function testConvectiveAcceleration(testCase, Orientation)
            % testConvectiveAcceleration
            % test the convective acceleration method of the HomogeneousGP class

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
            [U,p,gradp,del2U,dUdx,dUdy,dUdz] = taylorgreen(xquery, ABC, kappa);
            
            % find convective acceleration (u.grad)u
            a_conv      = U(1,:).*dUdx + U(2,:).*dUdy + U(3,:).*dUdz; % 3,n_x1*n_x2*n_x3

            % reshape to 3D arrays
            U           = reshape(U, [3 size(x1m)]);        % 3,n_x1,n_x2,n_x3
            a_conv      = reshape(a_conv, [3 size(x1m)]);   % 3,n_x1,n_x2,n_x3

            %% convert initial condition to weights
            U_weights   = fft(fft(fft(U,[],4),[],3),[],2);  % (3,n1,n2,n3)
            U_weights   = permute(U_weights, [1 5 2 3 4]);  % (3,1,n1,n2,n3)
            % check we recover original field
            U_test      = gp.designMatrixProduct(U_weights, xquery);
            U_test      = reshape(U_test, [3 size(x1m)]);
            testCase.verifyEqual(U_test, U, 'AbsTol', 1e-4, ...
                'Velocity field initial condition should match reference solution');

            %% compute convective acceleration field using convectiveAcceleration method
            a_conv_test = gp.convectiveAcceleration(xquery, U_weights);
            a_conv_test = reshape(a_conv_test, [3 size(x1m)]); % 3,n_x1,n_x2,n_x3

            %% compare to reference solution
            testCase.verifyEqual(a_conv_test, a_conv, 'AbsTol', 1e-6*rms(a_conv(:)), ...
                'Convective acceleration field should match reference solution for Taylor-Green vortex initial condition');
            
            %% debug plot
            return;
            figure(30+Orientation);
            clf;
            marker={'o','s','d'}
            for c=1:3
                plot(a_conv(c,:), a_conv_test(c,:), marker{c});
                hold on;
            end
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

        function testtoNormalisedWeights(testCase)
            % testtoNormalisedWeights
            % test that toNormalisedWeights and toProcessWeights are inverses

            %% create random weights
            T           = 5; % number of repeats
            w_vec       = randn(3*prod(testCase.gpmodel.n_x), T); % 3*n1*n2*n3,T

            % convert to tensor format and back
            w_four      = testCase.gpmodel.toProcessWeights(w_vec); % 3,n1,n2,n3,T
            w_vec_test  = testCase.gpmodel.toNormalisedWeights(w_four); % 3*n1*n2*n3,T
            w_four_test = testCase.gpmodel.toProcessWeights(w_vec_test);
            
            
            %% verify size
            testCase.verifySize(w_vec, [3*prod(testCase.gpmodel.n_x), T]);
            testCase.verifySize(w_vec_test, size(w_vec));
            testCase.verifySize(w_four, [3 T testCase.gpmodel.n_x]);

            %% verify equality
            testCase.verifyEqual(w_four, w_four_test, 'AbsTol', 1e-10);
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
            testCase.verifyEqual(R_dot_w_from_weights, R_dot_w_test, 'AbsTol', 100*gp.nufft_tolerance);

            %% debug plot
            return;
            figure(1005);
            clf;
            plot(R_dot_w_exact(:), R_dot_w_test(:), '.')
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