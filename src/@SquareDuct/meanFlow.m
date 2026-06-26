function [U, Psi] = meanFlow(obj, query)
    % meanFlow  Evaluate mean flow at query points
    %
    % Input:
    %  query (3,N) positions of N query points
    % Output:
    %  U     (3,N) mean flow velocity at query points
    %  Psi   (1,N) streamfunction at query points
    arguments
        obj     (1,1)   SquareDuct
        query   (3,:)   double
    end
    Q           = size(query, 2); % number of query points
    U           = zeros(3, Q);      % initialize output mean flow velocity

    %% evaluate streamwise velocity at query points
    y_q         = query(2,:);
    z_q         = query(3,:);
    Phi0_y      = obj.splinebasis(y_q); % N, n_basis
    Phi0_z      = obj.splinebasis(z_q); % N, n_basis
    Phi0_y_X    = Phi0_y * obj.UWeights;  % N, n_modes
    Phi0_z_X    = Phi0_z * obj.UWeights;  % N, n_modes
    U(1,:)      = sum(Phi0_y_X .* Phi0_z_X, 2)'; % 1,N

    %% evaluate in-plane velocity at query points
    Phi1_y      = obj.splinebasis(y_q, 1); % N, n_basis
    Phi1_z      = obj.splinebasis(z_q, 1); % N, n_basis
    Phi0_y_X    = Phi0_y * obj.PhiWeights;  % N, n_modes
    Phi0_z_X    = Phi0_z * obj.PhiWeights;  % N, n_modes
    Phi1_y_X    = Phi1_y * obj.PhiWeights;  % N, n_modes
    Phi1_z_X    = Phi1_z * obj.PhiWeights;  % N, n_modes
    B           = [0 1; -1 0]; % skew symmetric matrix for streamfunction decomposition
    U(2,:)      = +sum((Phi0_y_X*B) .* Phi1_z_X, 2)'; % 1,N
    U(3,:)      = -sum((Phi1_y_X*B) .* Phi0_z_X, 2)'; % 1,N

    %% if requested, also evaluate streamfunction at query points
    if nargout < 2
        return;
    end
    Psi         = sum((Phi0_y_X*B) .* Phi0_z_X, 2)'; % 1,N
end