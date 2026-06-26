function [f,g] = streamfunctionObjective(obj, x, pos, vel, weights)
    % streamfunctionObjective   
    % Objective function for fitting mean flow in square duct
    % The objective function is the mean squared error between the predicted and true streamfunction at the training data points.
    %
    % Input:
    %   x       (n_basis*2,1) vector of weights for basis splines for streamfunction field
    %   pos     (1,T) cell with (3,N) positions of N training data points at T time steps
    %   vel     (1,T) cell with (3,N) velocities of N training data points at T time steps
    %   weights (1,T) optional weights for training data points, if empty, all data points are weighted equally
    %
    % Output:
    %   f       (1,1) sum of squares residual between mean flow model and training data
    %   g       (n_basis*2,1) gradient of objective function with respect to weights x
    arguments
        obj     (1,1)   SquareDuct
        x       (:,1)   double
        pos     (1,:)   cell
        vel     (1,:)   cell
        weights (1,:)  {mustBeNonnegative} = []
    end

    T       = length(pos); % number of time steps
    X       = reshape(x, obj.n_basis, 2);
    M       = size(X, 2); % number of modes
    if isempty(weights)
        weights = ones(1, T);
    end
    assert(length(weights) == T, 'weights must have the same length as pos and vel');
    assert(length(vel) == T, 'vel must have the same length as pos');

    %% accumulate objective and its gradient over all time steps
    f       = 0; % initialize objective function value
    g       = 0; % initialise gradient value
    B       = [0 1; -1 0]; % skew symmetric matrix for streamfunction decomposition
    for t = 1 : T
        % extract positions and velocities of training data points at time step t
        y_n         = pos{t}(2,:);
        z_n         = pos{t}(3,:);
        v_n         = vel{t}(2,:)'; % N, 1
        w_n         = vel{t}(3,:)'; % N, 1
        % evaluate basis splines at training data points
        Phi0_y      = obj.splinebasis(y_n, 0); % N, n_basis
        Phi1_y      = obj.splinebasis(y_n, 1); % N, n_basis
        Phi0_z      = obj.splinebasis(z_n, 0); % N, n_basis
        Phi1_z      = obj.splinebasis(z_n, 1); % N, n_basis
        % evaluate model and its residual at training data points
        Phi0_y_X    = Phi0_y * X;  % N, 2
        Phi0_z_X    = Phi0_z * X;  % N, 2
        Phi1_y_X    = Phi1_y * X;  % N, 2
        Phi1_z_X    = Phi1_z * X;  % N, 2
        % V(y,z) = Phi0(y) * X * B * X' * Phi1(z)'
        % W(y,z) =-Phi1(y) * X * B * X' * Phi0(z)'
        V_model     = +sum((Phi0_y_X * B) .* Phi1_z_X, 2); % N, 1
        W_model     = -sum((Phi1_y_X * B) .* Phi0_z_X, 2); % N, 1
        % residuals for in-plane velocity components
        gamma_n     = v_n - V_model; % N, 1
        delta_n     = w_n - W_model; % N, 1
        f_t         = (sum(gamma_n.^2) + sum(delta_n.^2)); % accumulate objective function value
        f           = f + weights(t) * f_t;
        % compute gradient of objective function with respect to weights x
        g_t         = 2 * Phi1_z' * (gamma_n.*(Phi0_y_X*B')) ...
                    + 2 * Phi0_y' * (gamma_n.*(Phi1_z_X*B )) ...
                    + 2 * Phi0_z' * (delta_n.*(Phi1_y_X*B )) ...
                    + 2 * Phi1_y' * (delta_n.*(Phi0_z_X*B'));
        g           = g + weights(t) * g_t;
    end
    g = g(:); % reshape gradient to vector form
end
    