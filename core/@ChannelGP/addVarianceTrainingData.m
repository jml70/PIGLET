function addVarianceTrainingData(obj, pos, vel)
    % addVarianceTrainingData(xp, up, xq, uq)
    %
    % adds training data to estimate Reynolds stresses using basis splines
    %
    % Input:
    %   pos    (:,P)   double   spatial coordinates of P points
    %   vel    (3,P)   double   velocity vector at these points
    arguments
        obj     (1,1)   ChannelGP
        pos     (:,:)   double
        vel     (3,:)   double
    end
    P      = size(pos,2);
    assert(size(pos,1) == obj.inputDimension, 'pos must be of size (%d,:)', obj.inputDimension);
    assert(size(vel,2) == P, 'vel must be of size (3,%d)', P);

    %% add training data for Reynolds stresses
    %  3 x P array of velocity fluctuations
    uprime          = obj.reynolds(pos, vel);
    % Reynolds stresses
    Ui              = uprime'; % P x 3 array of velocity
    UiUj            = reshape(Ui, [P 1 3]) .* Ui; % P x 3 x 3 array
    % spline basis functions B0 as P x n_basis(1) array
    Phi1            = obj.splinebasis(pos(1,:), 0); % P x n_spline
    obj.CtC_UU      = obj.CtC_UU + Phi1.' * Phi1; % contribution to normal matrix
    % contribution to RHS
    obj.CtY_UU      = obj.CtY_UU    + reshape(Phi1.' * UiUj(:,:), [obj.n_basis(1) 3 3]);
    obj.n_train_UU = obj.n_train_UU + P; % number of training points
end
