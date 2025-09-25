function [uprime, ubar] = reynolds(obj, x, u)
    % reynolds(x, u)
    % evaluate the velocity fluctuation and mean flow
    %   u'(x,t) = u(x,t) - E[u]
    %   Ubar(x) = E[u]
    % 
    % Input:
    %   x       (3,n_x) spatial coordinate of data
    %   u       (3,n_x) velocity
    % Output:
    %   u'      (3,n_x) velocity fluctuation
    %   Ubar    (3,n_x) mean velocity at positoin x
    arguments
        obj     (1,1)   ChannelGP
        x       (3,:)   double
        u       (3,:)   double
    end
    n_points    = size(x,2);
    assert(size(u,2) == n_points, 'x and u must be the same size');
    
    %% get mean velocity
    ubar        = obj.meanFlow(x); % ubar is of size (3,n_points)

    %% reynolds decomposition of velocity
    uprime      = u-ubar;
end
