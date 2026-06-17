classdef SquareDuctTest < matlab.unittest.TestCase
    % SquareDuctTest   Test case for SquareDuct class
    properties
        duct
    end


    methods (TestClassSetup)
        function setup(testCase)
            % setup   Set up test case by creating an instance of SquareDuct class
            h       = 0.1; % half-width of square duct
            x       = linspace(0.01, 0.99, 10)*h; % grid points in x2 and x3 directions
            n_modes = 2; % number of modes for fitting mean flow
            testCase.duct = SquareDuct(x, h, n_modes);
        end
    end

    methods (Test)
        function testStreamwiseObjective(testCase)
            % testStreamwiseObjective   
            % Test streamwiseObjective function of SquareDuct class
            
            %% create some synthetic training data for testing
            duct = testCase.duct; %#ok<*PROP>
            T    = 10;      % number of time steps
            N    = 100;     % number of training data points at each time step
            h    = duct.h;  % half-width of square duct
            pos  = cell(1,T); % cell array to hold positions of training data points at each time step
            vel  = cell(1,T); % cell array to hold velocities of training data points at each time step
            for t = 1 : T
                pos{t} = rand(3,N)*h;
                vel{t} = randn(3,N);
            end
            % random regularisation factor
            Gamma = randn(duct.n_basis);
            Gamma = Gamma*Gamma';% should be positive definite

            %% test streamwiseObjective function
            n_x     = duct.n_basis*duct.n_modes;
            x       = rand(n_x, 1); % random weights
            [f0, g0] = duct.streamwiseObjective(x, pos, vel, Gamma); % evaluate objective function and its gradient at random weights
            % check finite difference approximation of gradient
            epsilon = 1e-6; % finite difference step size
            g_fd    = zeros(n_x,1); 
            for i = 1 : n_x
                x_plus = x;
                x_plus(i) = x_plus(i) + epsilon;
                f_plus = duct.streamwiseObjective(x_plus, pos, vel, Gamma);
                x_plus = x;
                x_plus(i) = x_plus(i) - epsilon;
                f_minus = duct.streamwiseObjective(x_plus, pos, vel, Gamma);
                g_fd(i) = (f_plus - f_minus) / (2*epsilon); % finite difference approximation of gradient
            end

            % check that finite difference approximation is close to analytical gradient
            testCase.verifyEqual(g0, g_fd, 'AbsTol', 1e-4*rms(g0), 'Gradient does not match finite difference approximation');

            return;
            %% debug plot
            figure(1);
            clf;
            plot(g0, g_fd, '.');
        end

        function testStreamfunctionObjective(testCase)
            % testStreamfunctionObjective   
            % Test streamfunctionObjective function of SquareDuct class
            
            %% create some synthetic training data for testing
            duct = testCase.duct; %#ok<*PROP>
            T    = 10;      % number of time steps
            N    = 100;     % number of training data points at each time step
            h    = duct.h;  % half-width of square duct
            pos  = cell(1,T); % cell array to hold positions of training data points at each time step
            vel  = cell(1,T); % cell array to hold velocities of training data points at each time step
            for t = 1 : T
                pos{t} = rand(3,N)*h;
                vel{t} = randn(3,N);
            end

            %% test streamfunctionObjective function
            n_x     = duct.n_basis*duct.n_modes;
            x       = rand(n_x, 1); % random weights
            [f0, g0] = duct.streamfunctionObjective(x, pos, vel); % evaluate objective function and its gradient at random weights
            % check finite difference approximation of gradient
            epsilon = 1e-4; % finite difference step size
            g_fd    = zeros(n_x,1); 
            for i = 1 : n_x
                x_plus = x;
                x_plus(i) = x_plus(i) + epsilon;
                f_plus = duct.streamfunctionObjective(x_plus, pos, vel);
                x_plus = x;
                x_plus(i) = x_plus(i) - epsilon;
                f_minus = duct.streamfunctionObjective(x_plus, pos, vel);
                g_fd(i) = (f_plus - f_minus) / (2*epsilon); % finite difference approximation of gradient
            end

            % check that finite difference approximation is close to analytical gradient
            testCase.verifyEqual(g0, g_fd, 'AbsTol', 1e-4*rms(g0), 'Gradient does not match finite difference approximation');

            %% debug plot
            figure(1);
            clf;
            plot(g0, g_fd, '.');
        end
    end
end