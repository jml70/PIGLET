function addMeanTrainingData(obj, pos, vel)
    % addMeanTrainingData(pos, vel)
    %
    % adds training data to build mean flow using basis splines
    % the flow is modelled as uniform in the streamwise and spanwise direction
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

    %% add training data for mean flow
    Phi1        = obj.splinebasis(pos(1,:)); % P x n_spline
    obj.CtC_U   = obj.CtC_U + Phi1.' * Phi1; % contribution to normal matrix
    obj.CtY_U   = obj.CtY_U + Phi1.' * vel.'; % contribution to rhs
    obj.n_train_U = obj.n_train_U + P; % number of training points
end
